"""Profiles one training step on a trained NeRF-Synthetic model, stage by stage.

Loads a scene and a trained .ply (examples/train_blender.py writes both),
builds the training-time optimizer and densification strategy, then times
every stage of a step with torch.mps.synchronize() around it:

    forward   activations, projection, SH colour, tile binning + sort,
              rasterize, loss (L1 + D-SSIM)
    backward  loss, rasterize, SH, projection, activations -- one
              torch.autograd.grad call per stage, so each is timed alone
    update    optimizer, strategy (every-step work, plus refinement
              amortised over its interval)

It also times the same step un-instrumented, as train_blender.py runs it.
Synchronising removes the CPU/GPU overlap, so the stages sum to more than
that; the difference is launch overhead and stalls the pipeline hides.

Counters: visible gaussians, (gaussian, tile) pairs, gaussians per tile,
and how far into each tile's list its pixels' last contributor lies -- the
share of the list a backward pass actually needs to walk.

Run it with the GPU otherwise idle: anything else on it skews every number.

Usage:
    uv run python examples/profile_step.py \\
        --ply examples/blender_out/lego/lego.ply --data ~/Downloads/lego
    uv run python examples/profile_step.py --ply ... --data ... --strategy mcmc
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from metalsplat import render
from metalsplat.camera import camera_extent
from metalsplat.data.blender import load_blender_scene
from metalsplat.densify import densify_and_prune, prune_low_opacity
from metalsplat.export import load_ply
from metalsplat.losses import gaussian_splatting_loss
from metalsplat.ops.project import project_gaussians
from metalsplat.ops.rasterize import _RasterizeGaussiansImpl
from metalsplat.ops.tiling import bin_and_sort_gaussians
from metalsplat.optim import SparseAdam, sh_lr_scale
from metalsplat.strategy import DefaultStrategy, MCMCStrategy, mcmc_noise_lr_for
from metalsplat.training import GaussianTrainingState, estimate_scene_scale

DEVICE = "mps"
# train_blender.py's learning rates; the means rate is a mid-schedule value.
LR_SCALES, LR_QUATS, LR_SH, LR_OPACITY = 0.005, 0.001, 0.0025, 0.05
DENSIFY_GRAD_THRESHOLD = 1.5e-6
BACKGROUND = (1.0, 1.0, 1.0)


def sync() -> None:
    torch.mps.synchronize()


class StageTimer:
    """Accumulates synchronised wall time per named stage, in ms."""

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = {}

    def __call__(self, name: str, fn):
        sync()
        t = time.perf_counter()
        out = fn()
        sync()
        self.samples.setdefault(name, []).append((time.perf_counter() - t) * 1e3)
        return out

    def add(self, name: str, ms: float) -> None:
        self.samples.setdefault(name, []).append(ms)

    def medians(self) -> dict[str, float]:
        return {k: statistics.median(v) for k, v in self.samples.items()}


def make_state(model, lr_means: float) -> GaussianTrainingState:
    def make_optimizer(m):
        return SparseAdam(
            [
                {"params": [m.means], "lr": lr_means},
                {"params": [m.raw_scales], "lr": LR_SCALES},
                {"params": [m.raw_quats], "lr": LR_QUATS},
                {"params": [m.raw_sh], "lr": LR_SH, "lr_scale": sh_lr_scale(m.raw_sh)},
                {"params": [m.raw_opacities], "lr": LR_OPACITY},
            ]
        )

    return GaussianTrainingState(model, make_optimizer)


def staged_step(state, strategy, cam, target, bg, lr_means, timer, counters):
    """One training step, every stage synchronised and timed on its own."""
    model = state.model
    state.optimizer.zero_grad()
    accum = state.grad_accum if strategy.needs_grad_accum else None

    # Forward. Leaves are re-created per stage so each backward stops there.
    def activations():
        return model.scales, model.quats, model.opacities

    scales, quats, opacities = timer("fwd activations", activations)
    a_scales, a_quats, a_opac = (
        t.detach().requires_grad_() for t in (scales, quats, opacities)
    )
    means = model.means

    def project():
        return project_gaussians(
            means, a_scales, a_quats, cam.R_wc, cam.t_wc, cam.fx, cam.fy,
            cam.cx, cam.cy, cam.img_width, cam.img_height,
        )  # fmt: skip

    means2d, depths, conics, radii, valid, _ = timer("fwd project", project)

    def sh():
        view_dirs = torch.nn.functional.normalize(means - cam.position, dim=-1)
        return model.colors_from_view(view_dirs)

    colors = timer("fwd SH colour", sh)
    r_means2d, r_conics, r_colors = (
        t.detach().requires_grad_() for t in (means2d, conics, colors)
    )
    r_opac = a_opac.detach().requires_grad_()

    def binning():
        return bin_and_sort_gaussians(
            r_means2d.detach(), depths.detach(), r_conics.detach(), radii.detach(),
            valid, cam.img_width, cam.img_height, opacities=r_opac.detach(),
        )  # fmt: skip

    bins = timer("fwd tile binning + sort", binning)

    def rasterize():
        return _RasterizeGaussiansImpl.apply(
            r_means2d, r_conics, r_opac, r_colors, depths, bins.sorted_gaussian_ids,
            bins.tile_bins, bins.tiles_x, cam.img_width, cam.img_height,
            bins.tile_size, bg, accum,
        )  # fmt: skip

    image, _, _ = timer("fwd rasterize", rasterize)
    l_image = image.detach().requires_grad_()

    def loss_fn():
        return gaussian_splatting_loss(l_image, target) + strategy.regularization(model)

    loss = timer("fwd loss (L1 + SSIM)", loss_fn)

    # Backward, stage by stage.
    reg_params = [model.raw_opacities, model.raw_scales]
    needs_reg = not isinstance(strategy.regularization(model), float)

    def loss_bwd():
        inputs = [l_image] + (reg_params if needs_reg else [])
        return torch.autograd.grad(loss, inputs, allow_unused=True)

    grads = timer("bwd loss (L1 + SSIM)", loss_bwd)
    g_image = grads[0]
    reg_grads = grads[1:] if needs_reg else [None, None]

    last_contributor = image.grad_fn.saved_tensors[7]

    def raster_bwd():
        return torch.autograd.grad(
            image, [r_means2d, r_conics, r_opac, r_colors], g_image
        )

    g_m2d, g_con, g_op, g_col = timer("bwd rasterize", raster_bwd)

    def sh_bwd():
        return torch.autograd.grad(colors, [model.raw_sh, means], g_col)

    g_sh, g_means_sh = timer("bwd SH colour", sh_bwd)

    def project_bwd():
        return torch.autograd.grad(
            [means2d, conics], [means, a_scales, a_quats], [g_m2d, g_con]
        )

    g_means_p, g_sc, g_q = timer("bwd project", project_bwd)

    def activation_bwd():
        return torch.autograd.grad(
            [scales, quats, opacities],
            [model.raw_scales, model.raw_quats, model.raw_opacities],
            [g_sc, g_q, g_op],
        )

    g_rs, g_rq, g_ro = timer("bwd activations", activation_bwd)

    def write_grads():
        model.means.grad = g_means_p + g_means_sh
        model.raw_sh.grad = g_sh
        model.raw_quats.grad = g_rq
        model.raw_opacities.grad = g_ro + (
            reg_grads[0] if reg_grads[0] is not None else 0
        )
        model.raw_scales.grad = g_rs + (reg_grads[1] if reg_grads[1] is not None else 0)

    timer("bwd gradient gather", write_grads)

    visible = valid > 0.5
    timer(
        "optimizer step", lambda: state.optimizer.step(strategy.optimizer_mask(visible))
    )
    timer("record visibility", lambda: state.record_visibility(visible))
    if isinstance(strategy, MCMCStrategy):
        timer("strategy: MCMC noise", lambda: strategy.inject_noise(model, lr_means))

    # Counters.
    tb = bins.tile_bins.long()
    lengths = (tb[:, 1] - tb[:, 0]).clamp_min(0)
    occupied = lengths > 0
    tile_size = bins.tile_size
    h, w = cam.img_height, cam.img_width
    lc = last_contributor.long().reshape(h, w)
    ty = torch.arange(h, device=lc.device) // tile_size
    tx = torch.arange(w, device=lc.device) // tile_size
    tile_of_pixel = (ty[:, None] * bins.tiles_x + tx[None, :]).reshape(-1)
    # Per tile, the furthest any pixel's last contributor reaches.
    reach = torch.full((tb.shape[0],), -1, dtype=torch.long, device=lc.device)
    reach.scatter_reduce_(0, tile_of_pixel, lc.reshape(-1), reduce="amax")
    used = (reach - tb[:, 0] + 1).clamp(min=0).float()
    counters.setdefault("tiles", []).append(int(tb.shape[0]))
    counters.setdefault("visible", []).append(int(visible.sum()))
    counters.setdefault("pairs", []).append(int(bins.sorted_gaussian_ids.numel()))
    counters.setdefault("per_tile", []).append(float(lengths[occupied].float().mean()))
    counters.setdefault("reach", []).append(
        float(used[occupied].sum() / lengths[occupied].sum())
    )


def plain_step(state, strategy, cam, target, bg, lr_means):
    """The step as train_blender.py runs it: no synchronisation inside."""
    state.optimizer.zero_grad()
    aux = render(
        state.model, cam, background=bg, return_aux=True, antialias=False,
        abs_grad_accum=state.grad_accum if strategy.needs_grad_accum else None,
    )  # fmt: skip
    loss = gaussian_splatting_loss(aux.image, target) + strategy.regularization(
        state.model
    )
    loss.backward()
    visible = aux.valid > 0.5
    state.optimizer.step(strategy.optimizer_mask(visible))
    state.record_visibility(visible)
    if isinstance(strategy, MCMCStrategy):
        strategy.inject_noise(state.model, lr_means)


def refine_ms(state, strategy, extent) -> tuple[str, float, int]:
    """Time of one refinement round and its interval, without keeping it."""
    sync()
    t = time.perf_counter()
    if isinstance(strategy, MCMCStrategy):
        strategy.relocate(state)
        strategy.grow(state)
        interval = strategy.refine_interval
        name = "strategy: MCMC relocate + grow"
    else:
        densify_and_prune(
            state.model, state.grad_accum, state.grad_count,
            scene_scale=0.01 * extent, grad_threshold=DENSIFY_GRAD_THRESHOLD,
            max_world_size=0.1 * extent,
        )  # fmt: skip
        prune_low_opacity(state.model)
        interval = strategy.densify_interval
        name = "strategy: densify + prune"
    sync()
    return name, (time.perf_counter() - t) * 1e3, interval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--strategy", choices=("default", "mcmc"), default="default")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--downscale", type=float, default=1.0)
    parser.add_argument("--json", type=Path, default=None, help="write results here")
    args = parser.parse_args()

    torch.manual_seed(0)
    scene = load_blender_scene(
        args.data.expanduser(), "train", device=DEVICE, downscale=args.downscale
    )
    model = load_ply(args.ply, device=DEVICE)
    extent = camera_extent(scene.cameras)
    # A mid-schedule means rate; only the MCMC noise's size depends on it.
    lr_means = 0.02 * estimate_scene_scale(model.means.detach()) * 0.1
    state = make_state(model, lr_means)
    if args.strategy == "mcmc":
        strategy = MCMCStrategy(
            cap_max=model.num_points, noise_lr=mcmc_noise_lr_for(lr_means, extent)
        )
    else:
        strategy = DefaultStrategy(
            split_scale=0.01 * extent, grad_threshold=DENSIFY_GRAD_THRESHOLD
        )
    bg = torch.tensor(BACKGROUND, device=DEVICE)
    cam0 = scene.cameras[0]
    print(
        f"{args.ply.name}: {model.num_points} gaussians, "
        f"{cam0.img_width}x{cam0.img_height}, {args.strategy} strategy",
        flush=True,
    )

    views = [i % len(scene.cameras) for i in range(args.warmup + args.steps)]
    timer, counters = StageTimer(), {}
    for k, i in enumerate(views):
        t = timer if k >= args.warmup else StageTimer()
        c = counters if k >= args.warmup else {}
        staged_step(
            state, strategy, scene.cameras[i], scene.images[i], bg, lr_means, t, c
        )

    for i in views[: args.warmup]:
        plain_step(state, strategy, scene.cameras[i], scene.images[i], bg, lr_means)
    sync()
    plain = []
    for i in views[args.warmup :]:
        sync()
        t0 = time.perf_counter()
        plain_step(state, strategy, scene.cameras[i], scene.images[i], bg, lr_means)
        sync()
        plain.append((time.perf_counter() - t0) * 1e3)

    name, ms, interval = refine_ms(state, strategy, extent)
    timer.add(f"{name} (/{interval})", ms / interval)

    med = timer.medians()
    total = sum(med.values())
    step_ms = statistics.median(plain)
    print(f"\n{'stage':44s} {'ms':>8s} {'share':>7s}")
    for stage, v in med.items():
        print(f"{stage:44s} {v:8.2f} {100 * v / total:6.1f}%")
    print(f"{'sum of stages (synchronised)':44s} {total:8.2f}")
    print(f"{'whole step, un-instrumented':44s} {step_ms:8.2f}")
    print(f"{'  difference (overlap the pipeline hides)':44s} {total - step_ms:8.2f}")
    cm = {k: statistics.median(v) for k, v in counters.items()}
    tiles = cm["tiles"]
    print(
        f"\nvisible gaussians {cm['visible']:.0f}  |  (gaussian, tile) pairs "
        f"{cm['pairs']:.0f} (~{cm['pairs'] / tiles:.0f} per tile, "
        f"{cm['per_tile']:.0f} per occupied tile)\n"
        f"last contributors reach {100 * cm['reach']:.0f}% of the tile lists "
        f"on average: the rest is walked by backward for nothing"
    )
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "ply": str(args.ply),
                    "strategy": args.strategy,
                    "num_gaussians": model.num_points,
                    "resolution": [cam0.img_width, cam0.img_height],
                    "stages_ms": med,
                    "sum_of_stages_ms": total,
                    "step_ms": step_ms,
                    "counters": cm,
                },
                indent=2,
            )
        )
        print(f"-> {args.json}")


if __name__ == "__main__":
    main()
