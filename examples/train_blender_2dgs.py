"""Trains and benchmarks 2DGS on a NeRF-Synthetic ("Blender") scene: the
protocol of examples/train_blender.py (100 training views, random
initialisation, 30k iterations, the final model scored on all 200 test views
on white) with the 2DGS paper's losses for bounded scenes.

Each step renders and compares on a new random background colour. On a fixed
white one, the normal loss grew a large sheet of white splats around lego:
smooth, hence rewarded, and invisible against white, except where it covered
the model.

Lego, 200 test views:

                                 PSNR   gaussians   mean depth error
    3DGS (train_blender.py)     35.49        246k              0.043
    2DGS, no regularizers       34.93         98k              0.042
    2DGS, white background      33.35        100k              0.103
    2DGS, random background     33.57         84k              0.044

The regularizers cost 1.4 dB; what they buy is a surface: the splats' normals
are a median 11 degrees from the rendered depth's, against 38 without them.
(Depth errors and angles: an earlier run of the same setup, 33.65 dB.)

Usage:
    uv run python examples/train_blender_2dgs.py --data ~/Downloads/lego
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from metalsplat import Gaussian2DModel, render_2dgs, save_ply_2dgs
from metalsplat.camera import camera_extent
from metalsplat.data.blender import load_blender_scene, random_init_points
from metalsplat.densify import reset_opacity
from metalsplat.densify2dgs import densify_and_prune_2dgs, prune_low_opacity_2dgs
from metalsplat.losses import (
    distortion_loss,
    gaussian_splatting_loss,
    normal_consistency_loss,
    psnr,
    ssim,
)
from metalsplat.optim import SparseAdam, sh_lr_scale
from metalsplat.training import (
    SORT_INTERVAL,
    GaussianTrainingState,
    calibrate_initial_scale,
    estimate_scene_scale,
    save_image,
)

DEVICE = "mps"
SEED = 0

# As in examples/train_blender.py
INIT_POINTS = 100_000
INIT_BOUND = 1.3
INIT_OPACITY = 0.1
LR_SH = 0.0025
LR_SCALES = 0.005
LR_QUATS = 0.001
LR_OPACITY = 0.05
SH_DEGREE = 3
DENSIFY_START = 500
DENSIFY_STOP = 15_000
DENSIFY_INTERVAL = 100
DENSIFY_GRAD_THRESHOLD = 1.5e-6
DENSIFY_MAX_POINTS = 1_000_000
PRUNE_MAX_WORLD_FRACTION = 0.1
OPACITY_RESET_INTERVAL = 3000

# The 2DGS paper's
SH_DEGREE_INTERVAL = 1000
PRUNE_OPACITY_THRESH = 0.05  # inside a densification round
LAMBDA_NORMAL, LAMBDA_NORMAL_START = 0.05, 7000
LAMBDA_DIST, LAMBDA_DIST_START = 1000.0, 3000  # 1000: bounded scenes

# Between rounds: below the 0.01 an opacity reset leaves (see
# examples/train_garden_2dgs.py).
STANDALONE_PRUNE_OPACITY_THRESH = 0.005

EVAL_EVERY = 5000
EVAL_SUBSET = 25  # test views scored at intermediate evals (all at the end)


@torch.no_grad()
def score(model, scene, background, stride=1):
    """Mean PSNR and SSIM over every `stride`-th view."""
    psnrs, ssims = [], []
    for i in range(0, len(scene.cameras), stride):
        pred = render_2dgs(model, scene.cameras[i], background=background).clamp(0, 1)
        psnrs.append(psnr(pred, scene.images[i]).item())
        ssims.append(ssim(pred, scene.images[i], fused=False).item())
    return sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="scene directory")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--iters", type=int, default=30_000)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    root = args.data.expanduser().resolve()
    out_dir = args.out or Path(__file__).parent / "blender_out" / f"{root.name}_2dgs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {root.name}...", flush=True)
    train = load_blender_scene(root, "train", device=DEVICE)
    test = load_blender_scene(root, "test", device=DEVICE)

    points, colors = random_init_points(INIT_POINTS, INIT_BOUND, device=DEVICE)
    scene_scale = estimate_scene_scale(points)
    init_scale = calibrate_initial_scale(points, train.cameras, scene_scale)
    # Random points lie on no surface, so there is nothing to align the disks
    # with (metalsplat.training.surface_aligned_quats).
    model = Gaussian2DModel(
        points,
        scales=torch.full((INIT_POINTS, 2), init_scale, device=DEVICE),
        colors=colors,
        opacities=torch.full((INIT_POINTS,), INIT_OPACITY, device=DEVICE),
        sh_degree=SH_DEGREE,
        active_sh_degree=0,
    ).to(DEVICE)

    max_world_size = PRUNE_MAX_WORLD_FRACTION * camera_extent(train.cameras)
    lr_means_init = 0.02 * scene_scale

    def make_optimizer(m: Gaussian2DModel) -> torch.optim.Optimizer:
        return SparseAdam(
            [
                {"params": [m.means], "lr": lr_means_init},
                {"params": [m.raw_sh], "lr": LR_SH, "lr_scale": sh_lr_scale(m.raw_sh)},
                {"params": [m.raw_scales], "lr": LR_SCALES},
                {"params": [m.raw_quats], "lr": LR_QUATS},
                {"params": [m.raw_opacities], "lr": LR_OPACITY},
            ]
        )

    state = GaussianTrainingState(model, make_optimizer)
    white = torch.ones(3, device=DEVICE)

    start = time.time()
    for step in range(1, args.iters + 1):
        lr_means = lr_means_init * 0.01 ** (step / args.iters)
        state.optimizer.param_groups[0]["lr"] = lr_means

        i = int(torch.randint(len(train.cameras), (1,)).item())
        cam = train.cameras[i]
        background = torch.rand(3, device=DEVICE)

        state.optimizer.zero_grad()
        aux = render_2dgs(
            state.model, cam, background=background, return_aux=True,
            abs_grad_accum=state.grad_accum,
        )  # fmt: skip
        loss = gaussian_splatting_loss(aux.image, train.image_on(i, background))
        if step > LAMBDA_NORMAL_START:
            loss = loss + LAMBDA_NORMAL * normal_consistency_loss(
                aux.normal, aux.depth, 1.0 - aux.final_T, cam
            )
        if step > LAMBDA_DIST_START:
            loss = loss + LAMBDA_DIST * distortion_loss(aux.distortion)
        loss.backward()
        visible = aux.valid > 0.5
        state.optimizer.step(visible)
        state.record_visibility(visible)

        if step <= DENSIFY_STOP and step % DENSIFY_INTERVAL == 0:
            if step >= DENSIFY_START:
                model, stats = densify_and_prune_2dgs(
                    state.model,
                    state.grad_accum,
                    state.grad_count,
                    grad_threshold=DENSIFY_GRAD_THRESHOLD,
                    prune_opacity_thresh=PRUNE_OPACITY_THRESH,
                    max_points=DENSIFY_MAX_POINTS,
                    max_world_size=(
                        max_world_size if step > OPACITY_RESET_INTERVAL else None
                    ),
                )
                state.replace_model(model, stats.source_index, stats.parent_index)
                state.reset_accumulators()
            if step % OPACITY_RESET_INTERVAL == 0 and step < DENSIFY_STOP:
                reset_opacity(state.model, optimizer=state.optimizer)
            model, _, kept = prune_low_opacity_2dgs(
                state.model, prune_opacity_thresh=STANDALONE_PRUNE_OPACITY_THRESH
            )
            state.replace_model(model, kept)
        if step % SORT_INTERVAL == 0:
            state.sort_by_position()
        if step % SH_DEGREE_INTERVAL == 0:
            state.model.increase_sh_degree()

        if step % 500 == 0 or step == 1:
            torch.mps.synchronize()
            elapsed = time.time() - start
            print(
                f"step {step:5d}  loss {loss.item():.5f}  n {state.model.num_points}  "
                f"({elapsed:.0f}s, {elapsed / step:.3f}s/step)",
                flush=True,
            )
        if step % EVAL_EVERY == 0 and step != args.iters:
            p, s = score(
                state.model, test, white, stride=len(test.cameras) // EVAL_SUBSET
            )
            print(
                f"  [step {step}] test subset: PSNR {p:.2f}  SSIM {s:.4f}", flush=True
            )

    torch.mps.synchronize()
    train_minutes = (time.time() - start) / 60
    save_ply_2dgs(state.model, out_dir / f"{root.name}.ply")

    print(f"Scoring all {len(test.cameras)} test views...", flush=True)
    p, s = score(state.model, test, white)
    with torch.no_grad():
        for k in range(3):
            aux = render_2dgs(
                state.model, test.cameras[k], background=white, return_aux=True
            )
            normal = torch.nn.functional.normalize(aux.normal, dim=-1) * 0.5 + 0.5
            covered = (aux.final_T < 0.5)[..., None]
            save_image(test.images[k], out_dir / f"test_{k}_gt.png")
            save_image(aux.image, out_dir / f"test_{k}_pred.png")
            save_image(
                torch.where(covered, normal, 1.0), out_dir / f"test_{k}_normal.png"
            )

    results = {
        "scene": root.name,
        "iterations": args.iters,
        "seed": SEED,
        "num_test_views": len(test.cameras),
        "psnr": p,
        "ssim": s,
        "num_gaussians": state.model.num_points,
        "train_minutes": train_minutes,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(
        f"\n{root.name}: PSNR {p:.2f}  SSIM {s:.4f}  | {state.model.num_points} "
        f"gaussians  | train {train_minutes:.1f} min\nResults -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
