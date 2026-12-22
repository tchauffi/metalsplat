"""Profiles one 2DGS training step on a trained COLMAP-scene model, stage by
stage: `profile_step.py` for `train_garden_2dgs.py`'s step.

Every stage is timed with torch.mps.synchronize() around it, then the same
step runs un-instrumented. The regularizers are both on, as they are for the
second half of a training run (the normal term starts at step 7000 of 15000).
Synchronising removes the CPU/GPU overlap, so the stages sum to more than the
whole step.

Run it with the GPU otherwise idle: anything else on it skews every number.

Usage:
    uv run python examples/profile_step_2dgs.py \\
        --ply examples/garden_2dgs.ply --data data/garden
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from profile_step import StageTimer, sync

from metalsplat import render_2dgs
from metalsplat.data.colmap import load_colmap_scene
from metalsplat.export2dgs import load_ply
from metalsplat.losses import (
    distortion_loss,
    gaussian_splatting_loss,
    normal_consistency_loss,
)
from metalsplat.ops.project_2dgs import project_gaussians_2dgs
from metalsplat.ops.rasterize_2dgs import _Rasterize2DGSImpl
from metalsplat.ops.sh import sh_colors
from metalsplat.ops.tiling import bin_and_sort_rects
from metalsplat.optim import SparseAdam, sh_lr_scale
from metalsplat.reference.rasterize_2dgs_ref import DEFAULT_FILTER_SIZE
from metalsplat.training import GaussianTrainingState, estimate_scene_scale

DEVICE = "mps"
NEAR = 0.2  # render_2dgs's default
# train_garden_2dgs.py's rates and weights; the means rate is mid-schedule.
LR_SCALES, LR_QUATS, LR_SH, LR_OPACITY = 0.005, 0.001, 0.0025, 0.05
LAMBDA_NORMAL, LAMBDA_DIST = 0.05, 100.0


def leaves(*tensors):
    return tuple(t.detach().requires_grad_() for t in tensors)


def staged_step(state, cam, target, bg, timer, counters):
    """One training step, every stage synchronised and timed on its own."""
    model, grad = state.model, torch.autograd.grad
    state.optimizer.zero_grad()

    # Forward. Leaves are re-created per stage so each backward stops there.
    opacities = timer("fwd opacity activation", lambda: model.opacities)
    projected = timer(
        "fwd project",
        lambda: project_gaussians_2dgs(
            model.means, model.raw_scales, model.raw_quats, cam.R_wc, cam.t_wc,
            cam.fx, cam.fy, cam.cx, cam.cy, cam.img_width, cam.img_height,
            near=NEAR, opacities=opacities.detach(), raw_params=True,
        ),
    )  # fmt: skip
    means2d, depths, rects, valid, transform, normal = projected
    colors = timer(
        "fwd SH colour",
        lambda: sh_colors(
            model.raw_sh, model.means, cam.position.to(model.means),
            model.active_sh_degree,
        ),
    )  # fmt: skip
    bins = timer(
        "fwd tile binning + sort",
        lambda: bin_and_sort_rects(
            rects.detach(), depths.detach(), valid, cam.img_width, cam.img_height
        ),
    )
    inputs = leaves(means2d, transform, normal, opacities, colors, depths)
    maps = timer(
        "fwd rasterize",
        lambda: _Rasterize2DGSImpl.apply(
            *inputs, bins.sorted_gaussian_ids, bins.tile_bins, bins.tiles_x,
            cam.img_width, cam.img_height, bins.tile_size, NEAR,
            DEFAULT_FILTER_SIZE, bg, state.grad_accum, state.pixel_count,
        ),
    )  # fmt: skip
    image, depth, normal_map, distortion, final_T = maps
    l_image, l_depth, l_normal, l_dist, l_final_T = leaves(
        image, depth, normal_map, distortion, final_T
    )
    photo = timer(
        "fwd loss (L1 + SSIM)", lambda: gaussian_splatting_loss(l_image, target)
    )
    regular = timer(
        "fwd regularizers",
        lambda: (
            LAMBDA_NORMAL
            * normal_consistency_loss(l_normal, l_depth, 1.0 - l_final_T, cam)
            + LAMBDA_DIST * distortion_loss(l_dist)
        ),
    )

    # Backward, stage by stage.
    (g_image,) = timer("bwd loss (L1 + SSIM)", lambda: grad(photo, [l_image]))
    g_depth, g_normal, g_dist, g_final_T = timer(
        "bwd regularizers",
        lambda: grad(regular, [l_depth, l_normal, l_dist, l_final_T]),
    )
    g_m2d, g_tr, g_n, g_op, g_col, g_z = timer(
        "bwd rasterize",
        lambda: grad(
            [image, depth, normal_map, distortion, final_T],
            inputs,
            [g_image, g_depth, g_normal, g_dist, g_final_T],
        ),
    )
    g_sh, g_means_sh = timer(
        "bwd SH colour", lambda: grad(colors, [model.raw_sh, model.means], g_col)
    )
    g_means, g_scales, g_quats = timer(
        "bwd project",
        lambda: grad(
            [means2d, depths, transform, normal],
            [model.means, model.raw_scales, model.raw_quats],
            [g_m2d, g_z, g_tr, g_n],
        ),
    )
    (g_ro,) = timer(
        "bwd opacity activation", lambda: grad(opacities, [model.raw_opacities], g_op)
    )

    def write_grads():
        model.means.grad = g_means + g_means_sh
        model.raw_sh.grad = g_sh
        model.raw_scales.grad = g_scales
        model.raw_quats.grad = g_quats
        model.raw_opacities.grad = g_ro

    timer("bwd gradient gather", write_grads)
    visible = valid > 0.5
    timer("optimizer step", lambda: state.optimizer.step(visible))
    timer("record visibility", lambda: state.record_visibility(visible))

    lengths = (bins.tile_bins[:, 1] - bins.tile_bins[:, 0]).float()
    counters.setdefault("visible", []).append(int(visible.sum()))
    counters.setdefault("pairs", []).append(int(bins.sorted_gaussian_ids.numel()))
    counters.setdefault("per_occupied_tile", []).append(
        float(lengths[lengths > 0].mean())
    )


def plain_step(state, cam, target, bg):
    """The step as train_garden_2dgs.py runs it: no synchronisation inside."""
    state.optimizer.zero_grad()
    aux = render_2dgs(
        state.model, cam, background=bg, return_aux=True,
        abs_grad_accum=state.grad_accum, pixel_count_accum=state.pixel_count,
    )  # fmt: skip
    loss = (
        gaussian_splatting_loss(aux.image, target)
        + LAMBDA_NORMAL
        * normal_consistency_loss(aux.normal, aux.depth, 1.0 - aux.final_T, cam)
        + LAMBDA_DIST * distortion_loss(aux.distortion)
    )
    loss.backward()
    visible = aux.valid > 0.5
    state.optimizer.step(visible)
    state.record_visibility(visible)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--downscale", type=float, default=2.0)
    parser.add_argument("--json", type=Path, default=None, help="write results here")
    args = parser.parse_args()

    scene = load_colmap_scene(
        args.data.expanduser(), device=DEVICE, downscale=args.downscale
    )
    model = load_ply(args.ply, device=DEVICE)
    lr_means = 0.02 * estimate_scene_scale(model.means.detach()) * 0.1

    def make_optimizer(m):
        return SparseAdam(
            [
                {"params": [m.means], "lr": lr_means},
                {"params": [m.raw_sh], "lr": LR_SH, "lr_scale": sh_lr_scale(m.raw_sh)},
                {"params": [m.raw_scales], "lr": LR_SCALES},
                {"params": [m.raw_quats], "lr": LR_QUATS},
                {"params": [m.raw_opacities], "lr": LR_OPACITY},
            ]
        )

    state = GaussianTrainingState(model, make_optimizer)
    state.sort_by_position()  # as training keeps them
    bg = torch.zeros(3, device=DEVICE)
    cam0 = scene.cameras[0]
    print(
        f"{args.ply.name}: {model.num_points} gaussians, "
        f"{cam0.img_width}x{cam0.img_height}",
        flush=True,
    )

    # Spread over the capture: consecutive frames see the same side of it.
    n = args.warmup + args.steps
    views = [(i * 37) % len(scene.cameras) for i in range(n)]
    timer, counters = StageTimer(), {}
    for k, i in enumerate(views):
        warm = k < args.warmup
        staged_step(
            state, scene.cameras[i], scene.images[i], bg,
            StageTimer() if warm else timer, {} if warm else counters,
        )  # fmt: skip

    plain = []
    for k, i in enumerate(views):
        sync()
        t0 = time.perf_counter()
        plain_step(state, scene.cameras[i], scene.images[i], bg)
        sync()
        if k >= args.warmup:
            plain.append((time.perf_counter() - t0) * 1e3)

    med = timer.medians()
    total, step_ms = sum(med.values()), statistics.median(plain)
    print(f"\n{'stage':44s} {'ms':>8s} {'share':>7s}")
    for stage, v in med.items():
        print(f"{stage:44s} {v:8.2f} {100 * v / total:6.1f}%")
    print(f"{'sum of stages (synchronised)':44s} {total:8.2f}")
    print(f"{'whole step, un-instrumented':44s} {step_ms:8.2f}")
    cm = {k: statistics.median(v) for k, v in counters.items()}
    print(
        f"\nvisible gaussians {cm['visible']:.0f}  |  (gaussian, tile) pairs "
        f"{cm['pairs']:.0f} ({cm['per_occupied_tile']:.0f} per occupied tile)"
    )
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "ply": str(args.ply),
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
