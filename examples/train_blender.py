"""Trains and benchmarks on a NeRF-Synthetic ("Blender") scene, following the
standard protocol published 3DGS numbers use: train on the `train` split
(100 views, 800x800), white background, random initialisation in a cube
around the object (there is no SfM point cloud), 30k iterations, then score
the *final* model on every `test` view (200). No checkpoint is selected on
test views -- the periodic evals are only progress logging.

The optimisation is the pipeline of examples/train_garden.py (L1 +
D-SSIM, SparseAdam, AbsGS densification at a fixed threshold,
opacity resets, SH degree 3), with what the data calls for: random init
instead of SfM points, a white background, and no loss-driven seeding
(that exists to fill sky gaps a sparse point cloud never reached; a random
cube init already covers the volume).

Rendering is plain 3DGS by default: no Mip-Splatting 3D filter and no
anti-aliasing opacity compensation. On lego (800x800, 200 test views;
these three runs used the first-round calibrated densify threshold, see
DENSIFY_GRAD_THRESHOLD):

    plain 3DGS (default)            35.27 PSNR  0.9818 SSIM  0.0212 LPIPS
    --filter3d --antialias          34.93       0.9817       0.0230
    --antialias                     35.88       0.9835       0.0196

The filter caps how thin a gaussian can get (~0.45 px), which blurs edges
at the training resolution; it buys clean zoomed-out renders, which this
benchmark does not measure. `--antialias` alone scores best *here*, but
the compensation is per-view and cannot be stored in a .ply: other 3DGS
viewers (Blender add-ons included) draw that model at 29.1 dB. A plain
model looks the same in every viewer.

Usage:
    uv run python examples/train_blender.py --data ~/Downloads/chair
    uv run python examples/train_blender.py --data ~/Downloads/lego --iters 7000
    uv run python examples/train_blender.py --data ~/Downloads/lego \
        --strategy mcmc --cap-max 245000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from metalsplat import GaussianModel, save_ply
from metalsplat import render as _render
from metalsplat.camera import camera_extent
from metalsplat.data.blender import load_blender_scene, random_init_points
from metalsplat.filter3d import compute_3d_filter
from metalsplat.losses import gaussian_splatting_loss, psnr, ssim
from metalsplat.optim import SparseAdam, sh_lr_scale
from metalsplat.strategy import DefaultStrategy, MCMCStrategy, mcmc_noise_lr_for
from metalsplat.training import (
    GaussianTrainingState,
    calibrate_initial_scale,
    estimate_scene_scale,
    save_image,
)

DEVICE = "mps"
SEED = 0

# Initialisation (reference 3DGS for synthetic scenes)
INIT_POINTS = 100_000
INIT_BOUND = 1.3
INIT_OPACITY = 0.1

# Same as examples/train_garden.py
LR_SH = 0.0025
LR_SCALES = 0.005
LR_QUATS = 0.001
LR_OPACITY = 0.05
SH_DEGREE = 3
FILTER_3D_SCALE = 0.2  # with --filter3d (the Mip-Splatting paper's value)
FILTER_3D_REFRESH = 1000
LAMBDA_DSSIM = 0.2
DENSIFY_START = 500
DENSIFY_STOP = 15_000
DENSIFY_INTERVAL = 100
# Absolute bar on a gaussian's average screen-space (AbsGS) gradient for
# it to split or clone, the same for every scene, as in the reference 3DGS.
# examples/train_garden.py instead calibrates it as the 90th percentile of
# the first densify round, which is fragile on these scenes: the random
# init is mostly pruned before that round, so what survives decides the bar.
# Across the 8 scenes it landed anywhere from 4.7e-7 to 5.4e-6. On ficus
# and mic (thin objects, high bars) that stalled densification at 13k-39k
# gaussians, 1.3-1.4 dB below the reference; on hotdog and ship (low bars)
# it grew 600k+ and trained for 35 minutes. Tuned at 800x800: the gradient
# is in pixels, so other resolutions shift it.
DENSIFY_GRAD_THRESHOLD = 1.5e-6
DENSIFY_GRAD_PERCENTILE = 0.9  # only with --calibrate-densify
DENSIFY_MAX_POINTS = 5_000_000
PRUNE_MAX_WORLD_FRACTION = 0.1
PERCENT_DENSE = 0.01
OPACITY_RESET_INTERVAL = 3000
OPACITY_RESET_STOP = 15_000
OPACITY_RESET_VALUE = 0.01
PRUNE_START = 100
PRUNE_INTERVAL = 100
PRUNE_OPACITY_THRESH = 0.005
# --strategy mcmc: the reference's default budget. For a comparison with
# the default strategy, pass that run's final gaussian count instead.
MCMC_CAP_MAX = 1_000_000

# Ablation switches, set from the command line (see main()).
ANTIALIAS = False  # Mip-Splatting opacity compensation; --antialias
EPS2D = 0.3  # screen-space dilation variance, px^2 (3DGS: 0.3, Mip-Splatting: 0.1)


def render(*args, **kwargs):
    return _render(*args, antialias=ANTIALIAS, eps2d=EPS2D, **kwargs)


EVAL_EVERY = 5000
EVAL_SUBSET = 25  # test views scored at intermediate evals (all at the end)
FPS_WARMUP = 10
FPS_FRAMES = 100


def score(model, cameras, images, background, filter_3d, save_dir=None, names=None):
    psnrs, ssims = [], []
    with torch.no_grad():
        for k, (cam, gt) in enumerate(zip(cameras, images)):
            pred = render(model, cam, background=background, filter_3d=filter_3d)
            pred = pred.clamp(0, 1)
            psnrs.append(psnr(pred, gt).item())
            # Always the PyTorch SSIM, so the reported metric is identical
            # whichever implementation trained the model.
            ssims.append(ssim(pred, gt, fused=False).item())
            if save_dir is not None:
                save_image(pred, save_dir / names[k])
    return psnrs, ssims


def measure_fps(model, cameras, background, filter_3d) -> float:
    with torch.no_grad():
        for cam in cameras[:FPS_WARMUP]:
            render(model, cam, background=background, filter_3d=filter_3d)
        torch.mps.synchronize()
        frames = [cameras[i % len(cameras)] for i in range(FPS_FRAMES)]
        start = time.perf_counter()
        for cam in frames:
            render(model, cam, background=background, filter_3d=filter_3d)
        torch.mps.synchronize()
        return len(frames) / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=30_000)
    parser.add_argument("--downscale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--save-renders", action="store_true", help="write every test render"
    )
    parser.add_argument(
        "--classical",
        action="store_true",
        help="train with the PyTorch SSIM and SparseAdam instead of the fused kernels",
    )
    parser.add_argument(
        "--filter3d",
        action="store_true",
        help="Mip-Splatting 3D smoothing filter (baked into the saved .ply)",
    )
    parser.add_argument(
        "--antialias",
        action="store_true",
        help="Mip-Splatting opacity compensation for the eps2d dilation; it "
        "cannot be saved in a .ply, so other viewers render the model without it",
    )
    parser.add_argument(
        "--ref-means-lr",
        action="store_true",
        help="ablation: reference means lr, 1.6e-4 -> 1.6e-6 times the camera extent",
    )
    parser.add_argument(
        "--eps2d",
        type=float,
        default=0.3,
        help="screen-space dilation variance in px^2 (Mip-Splatting uses 0.1)",
    )
    parser.add_argument(
        "--densify-threshold",
        type=float,
        default=DENSIFY_GRAD_THRESHOLD,
        help="absolute densification threshold on the average screen-space "
        "gradient (default %(default)g)",
    )
    parser.add_argument(
        "--calibrate-densify",
        action="store_true",
        help="instead calibrate the threshold as the 90th percentile of the "
        "first densify round, as examples/train_garden.py does",
    )
    parser.add_argument(
        "--strategy",
        choices=("default", "mcmc"),
        default="default",
        help="densification: 3DGS adaptive density control, or 3DGS-MCMC "
        "with a fixed budget (see metalsplat.strategy)",
    )
    parser.add_argument(
        "--cap-max",
        type=int,
        default=MCMC_CAP_MAX,
        help="with --strategy mcmc: the gaussian budget (default %(default)d)",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    scene_name = args.data.expanduser().resolve().name
    global ANTIALIAS, EPS2D
    ANTIALIAS = args.antialias
    EPS2D = args.eps2d
    filter_3d_scale = FILTER_3D_SCALE if args.filter3d else 0.0
    fused = not args.classical
    out_dir = args.out or Path(__file__).parent / "blender_out" / (
        scene_name
        + ("" if fused else "_classical")
        + ("_mcmc" if args.strategy == "mcmc" else "")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    num_iters = args.iters

    print(
        f"Loading {scene_name}... ({'fused' if fused else 'classical'} SSIM/Adam)",
        flush=True,
    )
    train = load_blender_scene(
        args.data.expanduser(), "train", device=DEVICE, downscale=args.downscale
    )
    test = load_blender_scene(
        args.data.expanduser(), "test", device=DEVICE, downscale=args.downscale
    )
    cam0 = train.cameras[0]
    print(
        f"{len(train.cameras)} train / {len(test.cameras)} test views "
        f"({cam0.img_width}x{cam0.img_height})",
        flush=True,
    )

    points, colors = random_init_points(INIT_POINTS, INIT_BOUND, device=DEVICE)
    scene_scale = estimate_scene_scale(points)
    init_scale = calibrate_initial_scale(points, train.cameras, scene_scale)
    model = GaussianModel(
        points,
        scales=torch.full((INIT_POINTS, 3), init_scale, device=DEVICE),
        colors=colors,
        opacities=torch.full((INIT_POINTS,), INIT_OPACITY, device=DEVICE),
        sh_degree=SH_DEGREE,
    ).to(DEVICE)

    extent = camera_extent(train.cameras)
    if args.ref_means_lr:
        lr_means_init, lr_means_final = 1.6e-4 * extent, 1.6e-6 * extent
    else:
        lr_means_init = 0.02 * scene_scale
        lr_means_final = lr_means_init * 0.01
    max_world_size = PRUNE_MAX_WORLD_FRACTION * extent
    split_scale = PERCENT_DENSE * extent
    print(
        f"init {INIT_POINTS} random points, scale {init_scale:.4f}; "
        f"means lr {lr_means_init:.5f} -> {lr_means_final:.5f}; extent {extent:.3f}",
        flush=True,
    )

    def make_optimizer(m: GaussianModel) -> torch.optim.Optimizer:
        return SparseAdam(
            [
                {"params": [m.means], "lr": lr_means_init},
                {"params": [m.raw_scales], "lr": LR_SCALES},
                {"params": [m.raw_quats], "lr": LR_QUATS},
                {
                    "params": [m.raw_sh],
                    "lr": LR_SH,
                    "lr_scale": sh_lr_scale(m.raw_sh),
                },
                {"params": [m.raw_opacities], "lr": LR_OPACITY},
            ],
            fused=fused,
        )

    def compute_filter_3d(m: GaussianModel):
        if not filter_3d_scale:
            return None
        return compute_3d_filter(
            m.means.detach(), train.cameras, sampling_scale=filter_3d_scale
        )

    background = torch.ones(3, device=DEVICE)
    state = GaussianTrainingState(
        model, make_optimizer, filter_3d=compute_filter_3d(model)
    )
    if args.strategy == "mcmc":
        strategy = MCMCStrategy(
            cap_max=args.cap_max, noise_lr=mcmc_noise_lr_for(lr_means_init, extent)
        )
    else:
        strategy = DefaultStrategy(
            split_scale=split_scale,
            max_world_size=max_world_size,
            # None = calibrate on the first round (--calibrate-densify).
            grad_threshold=None if args.calibrate_densify else args.densify_threshold,
            grad_percentile=DENSIFY_GRAD_PERCENTILE,
            max_points=DENSIFY_MAX_POINTS,
            densify_start=DENSIFY_START,
            densify_stop=DENSIFY_STOP,
            densify_interval=DENSIFY_INTERVAL,
            reset_interval=OPACITY_RESET_INTERVAL,
            reset_stop=OPACITY_RESET_STOP,
            reset_value=OPACITY_RESET_VALUE,
            prune_start=PRUNE_START,
            prune_interval=PRUNE_INTERVAL,
            prune_opacity=PRUNE_OPACITY_THRESH,
        )
    n_train = len(train.cameras)

    start = time.time()
    for step in range(1, num_iters + 1):
        t = step / num_iters
        lr_means = lr_means_init * (lr_means_final / lr_means_init) ** t
        state.optimizer.param_groups[0]["lr"] = lr_means

        idx = int(torch.randint(n_train, (1,)).item())
        cam, target = train.cameras[idx], train.images[idx]

        state.optimizer.zero_grad()
        aux = render(
            state.model,
            cam,
            background=background,
            return_aux=True,
            abs_grad_accum=state.grad_accum if strategy.needs_grad_accum else None,
            filter_3d=state.filter_3d,
        )
        loss = gaussian_splatting_loss(
            aux.image, target, lambda_dssim=LAMBDA_DSSIM, fused_ssim=fused
        ) + strategy.regularization(state.model)
        loss.backward()
        visible = aux.valid > 0.5
        state.optimizer.step(strategy.optimizer_mask(visible))
        state.record_visibility(visible)

        if step % 500 == 0 or step == 1:
            torch.mps.synchronize()
            elapsed = time.time() - start
            print(
                f"step {step:5d}  loss {loss.item():.5f}  n {state.model.num_points}  "
                f"({elapsed:.0f}s, {elapsed / step:.3f}s/step)",
                flush=True,
            )

        message = strategy.step(state, step, lr_means=lr_means)
        if message:
            print(f"  {message}", flush=True)

        if filter_3d_scale and step % FILTER_3D_REFRESH == 0:
            state.filter_3d = compute_filter_3d(state.model)

        if step % EVAL_EVERY == 0 and step != num_iters:
            p, s = score(
                state.model,
                test.cameras[:: len(test.cameras) // EVAL_SUBSET],
                test.images[:: len(test.cameras) // EVAL_SUBSET],
                background,
                state.filter_3d,
            )
            print(
                f"  [step {step}] test subset ({len(p)} views): "
                f"PSNR {sum(p) / len(p):.2f}  SSIM {sum(s) / len(s):.4f}",
                flush=True,
            )

    torch.mps.synchronize()
    train_seconds = time.time() - start

    save_ply(state.model, out_dir / f"{scene_name}.ply", filter_3d=state.filter_3d)
    render_dir = None
    if args.save_renders:
        render_dir = out_dir / "test_renders"
        render_dir.mkdir(exist_ok=True)
    else:
        for k in range(3):
            save_image(test.images[k], out_dir / f"test_{k}_gt.png")

    print(f"Scoring all {len(test.cameras)} test views...", flush=True)
    psnrs, ssims = score(
        state.model,
        test.cameras,
        test.images,
        background,
        state.filter_3d,
        save_dir=render_dir,
        names=test.image_names,
    )
    if render_dir is None:
        with torch.no_grad():
            for k in range(3):
                pred = render(
                    state.model,
                    test.cameras[k],
                    background=background,
                    filter_3d=state.filter_3d,
                )
                save_image(pred, out_dir / f"test_{k}_pred.png")
    fps = measure_fps(state.model, test.cameras, background, state.filter_3d)

    results = {
        "scene": scene_name,
        "iterations": num_iters,
        "fused_kernels": fused,
        "seed": args.seed,
        "strategy": args.strategy,
        "densify_threshold": getattr(strategy, "grad_threshold", None),
        "densify_threshold_calibrated": args.calibrate_densify,
        "mcmc_cap_max": args.cap_max if args.strategy == "mcmc" else None,
        "downscale": args.downscale,
        "filter_3d_scale": filter_3d_scale,
        "antialias": ANTIALIAS,
        "eps2d": EPS2D,
        "means_lr": [lr_means_init, lr_means_final],
        "resolution": [cam0.img_width, cam0.img_height],
        "num_test_views": len(psnrs),
        "psnr": sum(psnrs) / len(psnrs),
        "ssim": sum(ssims) / len(ssims),
        "num_gaussians": state.model.num_points,
        "train_minutes": train_seconds / 60,
        "render_fps": fps,
        "per_view_psnr": dict(zip(test.image_names, psnrs)),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(
        f"\n{scene_name}: PSNR {results['psnr']:.2f}  SSIM {results['ssim']:.4f}  "
        f"| {results['num_gaussians']} gaussians  "
        f"| train {results['train_minutes']:.1f} min  | {fps:.0f} fps",
        flush=True,
    )
    print(f"Results -> {out_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
