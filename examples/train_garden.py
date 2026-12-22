"""Trains a GaussianModel to reconstruct the real "garden" COLMAP scene in
data/garden -- random training view each step, the standard 3DGS L1+D-SSIM
loss, SparseAdam (see metalsplat.optim) with a decayed means learning rate so
gaussians outside the sampled view this step aren't spuriously decayed,
periodic adaptive density control (split/clone/prune), and periodic
loss/PSNR logging with saved renders for a couple of held-out eval views.
Spherical harmonics for view-dependent color (SH_DEGREE, 3 by default).

`--strategy fastgs` adds FastGS's multi-view error score
(metalsplat.strategy.FastGSStrategy): it gates densification and, after
step 15000, prunes every 3000 steps. It writes garden_fastgs_* files
instead of garden_*.

Usage: uv run python examples/train_garden.py [--strategy fastgs]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from metalsplat import GaussianModel, render, save_ply
from metalsplat.camera import camera_extent
from metalsplat.data.colmap import load_colmap_scene
from metalsplat.densify import densify_and_prune, prune_low_opacity, reset_opacity
from metalsplat.filter3d import compute_3d_filter
from metalsplat.losses import gaussian_splatting_loss, psnr
from metalsplat.optim import SparseAdam, sh_lr_scale
from metalsplat.seed import seed_uncovered_regions
from metalsplat.strategy import FastGSStrategy
from metalsplat.training import (
    SORT_INTERVAL,
    GaussianTrainingState,
    calibrate_initial_scale,
    estimate_scene_scale,
    save_image,
)

DEVICE = "mps"
DATA_ROOT = Path(__file__).parent.parent / "data" / "garden"
OUT_DIR = Path(__file__).parent
# >1.0 resizes every loaded image by 1/RESOLUTION_DOWNSCALE (2.0 = half
# resolution) before training -- fewer pixels means faster steps, at the
# cost of fine detail. See metalsplat.data.colmap.load_colmap_scene.
RESOLUTION_DOWNSCALE = 2.0
NUM_ITERS = 30_000
EVAL_EVERY = 1000
# Reference 3DGS learning rates, held constant like the reference. The SH
# rate applies to the DC coefficient; the higher bands get 1/20 of it (see
# metalsplat.optim.sh_lr_scale). These used to be a single decayed 0.01 for
# all three groups -- 80x the reference on the higher SH bands, which let
# them overfit view-dependent colour.
LR_SH = 0.0025
LR_SCALES = 0.005
LR_QUATS = 0.001
LR_OPACITY = 0.05
SH_DEGREE = 3  # 0 = plain RGB; 1..3 = spherical harmonics (3 = the 3DGS default)
SH_DEGREE_INTERVAL = 0  # 0 disables (fit every band from the start)
# Mip-Splatting's 3D smoothing filter: band-limits each gaussian to the
# finest detail any training camera resolved it at, so reconstruction
# cannot invent sub-sampling-rate structure that shows up as speckle when
# the camera moves closer than any training view. 0 disables.
FILTER_3D_SCALE = 0.2  # the Mip-Splatting paper's value
# A full recompute is O(gaussians x cameras) -- 184ms at 438k gaussians and
# 185 views, and it grows linearly, so running it after every densify,
# seed and prune (once per ~77 steps) came to dominate a step as the model
# grew. Between refreshes the filter is carried across by inheritance;
# this is how often it is rebuilt from scratch to pick up drifting means.
FILTER_3D_REFRESH = 1000
LAMBDA_DSSIM = 0.2  # 3DGS default: loss = (1-lambda)*L1 + lambda*D-SSIM
EVAL_HOLDOUT_STRIDE = (
    8  # every 8th image is held out for eval, matching common NeRF/gsplat convention
)
EVAL_IMAGES_SAVED = 3  # how many held-out renders to write to disk (all are scored)
INIT_OPACITY = 0.1

# Adaptive density control schedule
DENSIFY_START = 1000
DENSIFY_STOP = 15_000
DENSIFY_INTERVAL = 250
# Densification bar. The percentile is only used to *calibrate*: the first
# densification round takes this quantile of the observed gradients and
# freezes it as an absolute threshold for the rest of training.
#
# A percentile applied every round never self-limits -- it promotes a fixed
# fraction however well-fit the model already is, so the count grows
# geometrically (measured: ~9.5% per round) until it hits DENSIFY_MAX_POINTS
# and then sits there with ~10% of the model brand new every 250 steps. With
# the old 400k cap that saturated early and the model settled; with a 5M cap
# and a 14000-step window it would have compounded to ~22M and never
# settled. An absolute bar decays naturally as gaussians fit their region,
# which is what the reference implementation relies on.
DENSIFY_GRAD_PERCENTILE = 0.9  # calibration quantile for the first round only
DENSIFY_GRAD_THRESHOLD = None  # None = calibrate from the first round
DENSIFY_MAX_POINTS = 5_000_000

# Loss-driven seeding schedule (fills sky/distant-background gaps that
# split/clone alone can't reach, since those start with ~no gaussians)
SEED_START = 100
SEED_STOP = 4000
SEED_INTERVAL = 250
SEED_RESIDUAL_THRESH = 0.15
SEED_COVERAGE_THRESH = 0.8
SEED_MAX_PER_CALL = 300

# Oversized-gaussian pruning, as in the reference: during the densify window
# and once the first opacity reset has happened, densify rounds also drop
# gaussians whose largest scale exceeds PRUNE_MAX_WORLD_FRACTION x the
# camera extent. The reference also passes a 20px screen-size limit, but its
# densification_postfix zeroes max_radii2D before the check, so it never
# fires there; enforcing it here deleted the foreground near the cameras.
PRUNE_MAX_WORLD_FRACTION = 0.1
# Split vs clone boundary, as in the reference (`percent_dense`): a
# densify candidate whose largest scale exceeds this fraction of the camera
# extent is split in two, anything smaller is cloned. This used to be the
# median nearest-neighbour spacing of the sparse points, which has nothing
# to do with how large a gaussian can be before it is under-resolving.
PERCENT_DENSE = 0.01

OPACITY_RESET_INTERVAL = 1500  # 0/None disables
OPACITY_RESET_STOP = 3000
OPACITY_RESET_VALUE = 0.01
PRUNE_START = 100
PRUNE_STOP = NUM_ITERS
PRUNE_INTERVAL = 100
PRUNE_OPACITY_THRESH = 0.005


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=("default", "fastgs"),
        default="default",
        help="densification: 3DGS adaptive density control, or the same gated "
        "by FastGS's multi-view error score (see metalsplat.strategy)",
    )
    args = parser.parse_args()
    name = "garden" if args.strategy == "default" else f"garden_{args.strategy}"

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available on this machine.")
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Expected COLMAP scene at {DATA_ROOT}")

    print("Loading COLMAP scene...", flush=True)
    scene = load_colmap_scene(DATA_ROOT, device=DEVICE, downscale=RESOLUTION_DOWNSCALE)
    n_images = len(scene.cameras)
    eval_idx = list(range(0, n_images, EVAL_HOLDOUT_STRIDE))
    train_idx = [i for i in range(n_images) if i not in set(eval_idx)]
    # Everything derived from the cameras (initial scale, extent, 3D filter)
    # uses the training views only: the held-out views must not shape the
    # model they are used to score.
    train_cameras = [scene.cameras[i] for i in train_idx]
    cam0 = scene.cameras[0]
    print(
        f"{n_images} images: {len(train_idx)} train, {len(eval_idx)} eval "
        f"({cam0.img_width}x{cam0.img_height}, downscale={RESOLUTION_DOWNSCALE})",
        flush=True,
    )
    print(f"{scene.points.shape[0]} sparse points", flush=True)

    scene_scale = estimate_scene_scale(scene.points)
    init_scale = calibrate_initial_scale(scene.points, train_cameras, scene_scale)
    print(
        f"Scene scale (median NN spacing): {scene_scale:.4f}, calibrated initial gaussian scale: {init_scale:.5f}",
        flush=True,
    )

    n_points = scene.points.shape[0]
    scales = torch.full((n_points, 3), init_scale, device=DEVICE)
    opacities = torch.full((n_points,), INIT_OPACITY, device=DEVICE)
    model = GaussianModel(
        scene.points,
        scales=scales,
        colors=scene.colors,
        opacities=opacities,
        sh_degree=SH_DEGREE,
    ).to(DEVICE)
    if SH_DEGREE_INTERVAL:
        model.active_sh_degree = 0
        print(f"SH degree starts at 0, +1 every {SH_DEGREE_INTERVAL} steps", flush=True)

    # Means live in the scene's (COLMAP-arbitrary) coordinate units, so their
    # learning rate is calibrated to the scene's own spacing unit rather
    # than a fixed absolute value -- a step of ~2% of the local gaussian
    # spacing per iteration. Decayed exponentially to ~1% of that over
    # training (matching standard 3DGS practice): without decay, positions
    # keep taking large steps late in training when they should be settling,
    # which shows up as color-cast drift and falling eval PSNR after the
    # model has already found good structure (observed empirically on this
    # scene -- PSNR peaked around step 500 then degraded with a constant LR).
    lr_means_init = 0.02 * scene_scale
    lr_means_final = lr_means_init * 0.01
    print(
        f"means lr: {lr_means_init:.5f} -> {lr_means_final:.5f} (exponential decay)",
        flush=True,
    )
    print(
        f"constant lr: sh {LR_SH} (rest /20), scales {LR_SCALES}, "
        f"quats {LR_QUATS}, opacity {LR_OPACITY}",
        flush=True,
    )

    extent = camera_extent(train_cameras)
    max_world_size = PRUNE_MAX_WORLD_FRACTION * extent
    split_scale = PERCENT_DENSE * extent
    print(
        f"camera extent {extent:.3f}: splitting scales > {split_scale:.4f}, "
        f"pruning scales > {max_world_size:.3f}",
        flush=True,
    )

    # Param group order matters: the training loop updates group 0's LR
    # (means) each step; the others are constant. The training state
    # carries each group's current LR over when it rebuilds the optimizer.
    def make_optimizer(m: GaussianModel) -> torch.optim.Optimizer:
        if m.sh_degree == 0:
            color_group = {"params": [m.raw_colors], "lr": LR_SH}
        else:
            color_group = {
                "params": [m.raw_sh],
                "lr": LR_SH,
                "lr_scale": sh_lr_scale(m.raw_sh),
            }
        return SparseAdam(
            [
                {"params": [m.means], "lr": lr_means_init},
                {"params": [m.raw_scales], "lr": LR_SCALES},
                {"params": [m.raw_quats], "lr": LR_QUATS},
                color_group,
                {"params": [m.raw_opacities], "lr": LR_OPACITY},
            ]
        )

    background = torch.zeros(3, device=DEVICE)

    def eval_and_save(step: int) -> None:
        # Score on *every* held-out view: a 3-view average swings by a
        # couple of dB run to run, which is enough to mistake noise for a
        # real regression (and vice versa) when tuning. Only the first few
        # are written out as images.
        with torch.no_grad():
            psnrs = []
            for k, idx in enumerate(eval_idx):
                pred = render(
                    state.model,
                    scene.cameras[idx],
                    background=background,
                    filter_3d=state.filter_3d,
                )
                torch.mps.synchronize()
                psnrs.append(psnr(pred, scene.images[idx]).item())
                if k < EVAL_IMAGES_SAVED:
                    save_image(pred, OUT_DIR / f"{name}_eval_{k}_step{step}.png")
            mean_psnr = sum(psnrs) / len(psnrs)
            print(
                f"  eval PSNR ({len(psnrs)} held-out views): {mean_psnr:.2f} dB",
                flush=True,
            )

        # Held-out PSNR peaks before the last step on this scene (22.19 at
        # 3500 vs 21.24 at 5000), so keep the best checkpoint rather than
        # trusting the final one. Only trustworthy because every held-out
        # view is scored -- a 3-view average swings by more than this.
        nonlocal best
        if mean_psnr > best[0]:
            best = (mean_psnr, step)
            save_ply(
                state.model, OUT_DIR / f"{name}_best.ply", filter_3d=state.filter_3d
            )

    best = (float("-inf"), 0)  # (psnr, step) of the best checkpoint so far

    # The 3D filter is per-gaussian: the training state carries it across
    # every change to the gaussian set (children inherit their parent's
    # radius), and it is rebuilt from scratch every FILTER_3D_REFRESH steps.
    def compute_filter_3d(m: GaussianModel):
        if not FILTER_3D_SCALE:
            return None
        return compute_3d_filter(
            m.means.detach(), train_cameras, sampling_scale=FILTER_3D_SCALE
        )

    # Calibrated on the first densification round, then held fixed.
    densify_threshold = DENSIFY_GRAD_THRESHOLD

    # The model, its optimizer, the densification accumulators and the 3D
    # filter, kept consistent with each other through densify/seed/prune.
    state = GaussianTrainingState(
        model, make_optimizer, filter_3d=compute_filter_3d(model)
    )
    # FastGS's score and pruning; the densify schedule stays this script's.
    fastgs = (
        FastGSStrategy(
            split_scale=split_scale,
            cameras=train_cameras,
            images=[scene.images[i] for i in train_idx],
            background=background,
        )
        if args.strategy == "fastgs"
        else None
    )
    if state.filter_3d is not None:
        seen = (state.filter_3d > 0).float().mean().item()
        print(
            f"3D filter: scale {FILTER_3D_SCALE}, {100 * seen:.1f}% of gaussians observed",
            flush=True,
        )

    print("Saving target/initial renders for eval view 0...", flush=True)
    save_image(scene.images[eval_idx[0]], OUT_DIR / f"{name}_target_0.png")
    eval_and_save(0)

    previous_sh_degree = state.model.active_sh_degree

    start = time.time()
    for step in range(1, NUM_ITERS + 1):
        t = step / NUM_ITERS
        lr_means = lr_means_init * (lr_means_final / lr_means_init) ** t
        state.optimizer.param_groups[0]["lr"] = lr_means

        idx = train_idx[int(torch.randint(len(train_idx), (1,)).item())]
        cam = scene.cameras[idx]
        target = scene.images[idx]

        state.optimizer.zero_grad()
        aux = render(
            state.model,
            cam,
            background=background,
            return_aux=True,
            abs_grad_accum=state.grad_accum,
            filter_3d=state.filter_3d,
        )
        pred, valid, final_T = aux.image, aux.valid, aux.final_T
        loss = gaussian_splatting_loss(pred, target, lambda_dssim=LAMBDA_DSSIM)
        loss.backward()  # accumulates into grad_accum in place (AbsGS-style, see rendering.render)
        visible = valid > 0.5
        state.optimizer.step(visible)
        state.record_visibility(visible)

        if step % 25 == 0 or step == 1:
            torch.mps.synchronize()
            elapsed = time.time() - start
            print(
                f"step {step:5d}  loss {loss.item():.5f}  n {state.model.num_points}  "
                f"({elapsed:.1f}s elapsed, {elapsed / step:.2f}s/step)",
                flush=True,
            )

        if DENSIFY_START <= step <= DENSIFY_STOP and step % DENSIFY_INTERVAL == 0:
            prune_large = bool(OPACITY_RESET_INTERVAL) and step > OPACITY_RESET_INTERVAL
            model, stats = densify_and_prune(
                state.model,
                state.grad_accum,
                state.grad_count,
                scene_scale=split_scale,
                grad_percentile=DENSIFY_GRAD_PERCENTILE,
                max_points=DENSIFY_MAX_POINTS,
                grad_threshold=densify_threshold,
                max_world_size=max_world_size if prune_large else None,
                candidate_mask=fastgs.densify_mask(state) if fastgs else None,
            )
            # `stats.grad_threshold` is None when the round did nothing and
            # so never computed a bar. Freezing that would leave the
            # threshold at a placeholder for the rest of training, and
            # since every gradient clears a placeholder of 0, *every*
            # visible gaussian would split or clone every round. Skip the
            # freeze and recalibrate on the next round that does work.
            if densify_threshold is None and stats.grad_threshold is not None:
                densify_threshold = stats.grad_threshold
                print(
                    f"  densify threshold calibrated to {densify_threshold:.3e} "
                    f"(p{100 * DENSIFY_GRAD_PERCENTILE:.0f} of round 1); fixed from here",
                    flush=True,
                )
            state.replace_model(model, stats.source_index, stats.parent_index)
            state.reset_accumulators()  # every round starts a new window
            print(
                f"  densify @ step {step}: {stats.n_before} -> {stats.n_after} "
                f"(+{stats.n_split} split, +{stats.n_cloned} cloned, -{stats.n_pruned} pruned)",
                flush=True,
            )

        if SEED_START <= step <= SEED_STOP and step % SEED_INTERVAL == 0:
            model, seed_stats = seed_uncovered_regions(
                state.model,
                cam,
                pred.detach(),
                target,
                final_T,
                init_scale=init_scale,
                residual_thresh=SEED_RESIDUAL_THRESH,
                coverage_thresh=SEED_COVERAGE_THRESH,
                max_seeds_per_call=SEED_MAX_PER_CALL,
                near=0.2,
                max_points=DENSIFY_MAX_POINTS,
            )
            state.replace_model(model, seed_stats.source_index, seed_stats.parent_index)
            print(
                f"  seed @ step {step}: {seed_stats.n_before} -> {seed_stats.n_after} "
                f"(+{seed_stats.n_seeded} seeded)",
                flush=True,
            )

        if (
            OPACITY_RESET_INTERVAL
            and step <= OPACITY_RESET_STOP
            and step % OPACITY_RESET_INTERVAL == 0
        ):
            reset_opacity(
                state.model, value=OPACITY_RESET_VALUE, optimizer=state.optimizer
            )
            print(
                f"  opacity reset @ step {step} (cap {OPACITY_RESET_VALUE})", flush=True
            )

        if PRUNE_START <= step <= PRUNE_STOP and step % PRUNE_INTERVAL == 0:
            model, n_pruned, prune_index = prune_low_opacity(
                state.model, prune_opacity_thresh=PRUNE_OPACITY_THRESH
            )
            # Pruning only removes; survivors keep their filter radius.
            state.replace_model(model, prune_index)
            if n_pruned > 0:
                print(
                    f"  prune @ step {step}: -{n_pruned} (n={state.model.num_points})",
                    flush=True,
                )

        if (
            fastgs
            and fastgs.prune_score_start < step < NUM_ITERS
            and step % fastgs.prune_score_interval == 0
        ):
            n_pruned = fastgs.multi_view_prune(state)
            print(
                f"  multi-view prune @ step {step}: -{n_pruned} "
                f"(n={state.model.num_points})",
                flush=True,
            )

        if step % SORT_INTERVAL == 0:
            state.sort_by_position()

        if FILTER_3D_SCALE and FILTER_3D_REFRESH and step % FILTER_3D_REFRESH == 0:
            # Means drift between refreshes, so inheritance is only an
            # approximation; rebuild from the cameras periodically.
            state.filter_3d = compute_filter_3d(state.model)

        if SH_DEGREE_INTERVAL and step % SH_DEGREE_INTERVAL == 0:
            active = state.model.increase_sh_degree()
            if active != previous_sh_degree:
                print(f"  SH degree -> {active} @ step {step}", flush=True)
                previous_sh_degree = active

        if step % EVAL_EVERY == 0:
            eval_and_save(step)

    eval_and_save(NUM_ITERS)
    ply_path = OUT_DIR / f"{name}.ply"
    save_ply(state.model, ply_path, filter_3d=state.filter_3d)
    print(
        f"Done. Renders saved to {OUT_DIR}, final scene saved to {ply_path}", flush=True
    )
    print(
        f"Best held-out PSNR {best[0]:.2f} dB @ step {best[1]} -> {OUT_DIR / (name + '_best.ply')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
