"""Densification strategies: how the set of gaussians changes during training.

A strategy owns every decision about adding, removing, moving or resetting
gaussians, so a training script switches between them by constructing a
different one and leaves its loop alone. Two are provided:

- `DefaultStrategy`: adaptive density control from the original 3DGS
  paper (Kerbl et al. 2023). Clone small gaussians and split large ones
  whose screen-space gradient is high, prune near-transparent and
  oversized ones, and reset opacities periodically.
- `MCMCStrategy`: 3D Gaussian Splatting as Markov Chain Monte Carlo
  (Kheradmand et al. 2024). Keep a hard budget of gaussians, relocate
  dead (near-transparent) ones onto live ones instead of pruning them,
  grow by a fixed fraction until the budget, perturb low-opacity
  gaussians with noise, and regularise opacity and scale.

A training loop calls three hooks per step:

    loss = loss + strategy.regularization(state.model)
    loss.backward()
    state.optimizer.step(visible)
    state.record_visibility(visible)
    strategy.step(state, step, lr_means=current_means_lr)

with `state.optimizer.step(strategy.optimizer_mask(visible))` in place of
`step(visible)`, and passes `state.grad_accum` to the renderer only when
`strategy.needs_grad_accum` is true. Strategies work on a
`metalsplat.training.GaussianTrainingState`, which carries the optimizer's
moments and the per-gaussian accumulators along when the model is
replaced.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from metalsplat.camera import Camera
from metalsplat.densify import densify_and_prune, prune_low_opacity, reset_opacity
from metalsplat.losses import ssim
from metalsplat.optim import NEW_GAUSSIAN
from metalsplat.rendering import contribution_counts, render
from metalsplat.sh_color import logit
from metalsplat.splat_model import SplatModel
from metalsplat.training import SORT_INTERVAL, GaussianTrainingState
from metalsplat.utils.quaternion import quat_to_rotmat


class Strategy:
    """Base class: a strategy that never changes the model."""

    # Whether step() reads state.grad_accum, i.e. whether the renderer
    # should accumulate absolute screen-space gradients into it.
    needs_grad_accum: bool = False

    def regularization(self, model: SplatModel) -> torch.Tensor | float:
        """Extra loss term for this step, added before backward()."""
        return 0.0

    def optimizer_mask(self, visible: torch.Tensor) -> torch.Tensor:
        """The gaussians the (sparse) optimizer should update this step.
        Default: the visible ones, as in the reference 3DGS."""
        return visible

    def step(
        self, state: GaussianTrainingState, step: int, lr_means: float
    ) -> str | None:
        """Runs after the optimizer step. `step` counts from 1; `lr_means`
        is the means' learning rate this step. Returns a line worth
        logging, or None."""
        return None


@dataclass
class DefaultStrategy(Strategy):
    """Adaptive density control (3DGS): split, clone, prune, opacity reset.

    `grad_threshold` is the absolute bar on a gaussian's average
    screen-space gradient for it to split or clone. None calibrates it on
    the first densify round as the `grad_percentile` quantile and freezes
    it there (see metalsplat.densify.densify_and_prune for why it must be
    frozen). `split_scale` is the split/clone boundary on a gaussian's
    largest world-space scale (the reference uses 0.01 x the camera
    extent), and `max_world_size` prunes gaussians larger than it once
    the first opacity reset has passed (reference: 0.1 x the extent).
    """

    split_scale: float
    max_world_size: float | None = None
    grad_threshold: float | None = None
    grad_percentile: float = 0.9
    max_points: int | None = 5_000_000
    densify_start: int = 500
    densify_stop: int = 15_000
    densify_interval: int = 100
    reset_interval: int = 3000
    reset_stop: int = 15_000
    reset_value: float = 0.01
    prune_start: int = 100
    prune_interval: int = 100
    prune_opacity: float = 0.005

    needs_grad_accum = True

    def step(
        self, state: GaussianTrainingState, step: int, lr_means: float
    ) -> str | None:
        message = None
        if (
            self.densify_start <= step <= self.densify_stop
            and step % self.densify_interval == 0
        ):
            prune_large = step > self.reset_interval
            candidate_mask = self.densify_mask(state)
            model, stats = densify_and_prune(
                state.model,
                state.grad_accum,
                state.grad_count,
                scene_scale=self.split_scale,
                grad_percentile=self.grad_percentile,
                max_points=self.max_points,
                grad_threshold=self.grad_threshold,
                max_world_size=self.max_world_size if prune_large else None,
                candidate_mask=candidate_mask,
            )
            if self.grad_threshold is None and stats.grad_threshold is not None:
                self.grad_threshold = stats.grad_threshold
                message = f"densify threshold fixed at {self.grad_threshold:.3e}"
            state.replace_model(model, stats.source_index, stats.parent_index)
            state.reset_accumulators()

        # Strictly before the stop, as the reference does (`iteration <
        # densify_until_iter`): a reset on the last densify step has no
        # densification after it to benefit from, only recovery to pay for.
        if step < self.reset_stop and step % self.reset_interval == 0:
            reset_opacity(
                state.model, value=self.reset_value, optimizer=state.optimizer
            )

        if self.prune_start <= step and step % self.prune_interval == 0:
            model, _, prune_index = prune_low_opacity(
                state.model, prune_opacity_thresh=self.prune_opacity
            )
            state.replace_model(model, prune_index)
        if step % SORT_INTERVAL == 0:
            state.sort_by_position()
        return message

    def densify_mask(self, state: GaussianTrainingState) -> torch.Tensor | None:
        """An (N,) bool a gaussian must pass, besides the gradient bar, to be
        split or cloned in this densify round. None: no extra condition."""
        return None


@dataclass
class FastGSStrategy(DefaultStrategy):
    """3DGS adaptive density control, densifying and pruning by where several
    views agree the reconstruction is wrong: FastGS's multi-view consistent
    densification and pruning (VCD and VCP; Ren et al. 2025, arXiv
    2511.04283).

    Both use a few training views sampled at random (`num_views`). In each,
    the per-pixel L1 error (mean over channels) is min-max normalised and
    thresholded at `error_threshold`, marking the view's worst pixels, and
    each gaussian's count is the number of marked pixels it is blended into
    (metalsplat.rendering.contribution_counts).

    - VCD: a gaussian may split or clone only if its count, averaged over
      the views and floored, exceeds `score_threshold`, as well as passing
      the gradient bar.
    - VCP: every `prune_score_interval` steps strictly between
      `prune_score_start` and `prune_score_stop`, its counts are summed
      over the views weighted by each view's photometric loss
      ((1 - w) L1 + w (1 - SSIM), w = `ssim_weight`), min-max normalised
      over the gaussians, and gaussians scoring above
      `prune_score_threshold` -- or with opacity below
      `prune_score_opacity` -- are removed.

    Defaults are the paper's code's: 10 views, 0.1, 5, a densify round
    every 500 steps, and pruning at 18k, 21k, 24k and 27k steps with 0.9
    and 0.1. Its densify-time pruning, which removes only half of the
    usual candidates, is not reproduced: pruning here keeps
    DefaultStrategy's own schedule. Everything else is DefaultStrategy.

    `cameras` and `images` are the training views; `background` and
    `antialias` must match how training renders them (the state's
    `filter_3d`, if any, is applied as training applies it).
    """

    cameras: Sequence[Camera] = ()
    images: Sequence[torch.Tensor] = ()
    background: torch.Tensor | None = None
    antialias: bool = True
    num_views: int = 10
    error_threshold: float = 0.1
    score_threshold: float = 5.0
    densify_interval: int = 500
    prune_score_start: int = 15_000
    prune_score_stop: int = 30_000
    prune_score_interval: int = 3000
    prune_score_threshold: float = 0.9
    prune_score_opacity: float = 0.1
    ssim_weight: float = 0.2

    @torch.no_grad()
    def _view_scores(
        self, state: GaussianTrainingState
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Over `num_views` sampled views: each gaussian's summed count of
        marked pixels, the same weighted by each view's photometric loss,
        and the number of views."""
        if not self.cameras:
            raise ValueError("FastGSStrategy needs the training cameras and images")
        model = state.model
        device = model.means.device
        k = min(self.num_views, len(self.cameras))
        counts = torch.zeros(model.num_points, dtype=torch.int64, device=device)
        weighted = torch.zeros(model.num_points, device=device)
        for i in torch.randperm(len(self.cameras))[:k].tolist():
            cam, target = self.cameras[i], self.images[i]
            image = render(
                model,
                cam,
                background=self.background,
                antialias=self.antialias,
                filter_3d=state.filter_3d,
            )
            error = (image - target).abs().mean(dim=-1)
            lo, hi = error.min(), error.max()
            mask = (error - lo) / (hi - lo).clamp_min(1e-12) > self.error_threshold
            view_counts = contribution_counts(
                model, cam, mask, antialias=self.antialias, filter_3d=state.filter_3d
            ).long()
            photo = (1.0 - self.ssim_weight) * error.mean() + self.ssim_weight * (
                1.0 - ssim(image, target)
            )
            counts += view_counts
            weighted += view_counts.float() * photo
        return counts, weighted, k

    def densify_mask(self, state: GaussianTrainingState) -> torch.Tensor:
        counts, _, k = self._view_scores(state)
        return torch.div(counts, k, rounding_mode="floor") > self.score_threshold

    @torch.no_grad()
    def multi_view_prune(self, state: GaussianTrainingState) -> int:
        """VCP's pruning round: removes the gaussians whose normalised
        multi-view score exceeds `prune_score_threshold`, or whose opacity
        is below `prune_score_opacity`. Returns how many were removed."""
        _, weighted, _ = self._view_scores(state)
        lo, hi = weighted.min(), weighted.max()
        score = (weighted - lo) / (hi - lo).clamp_min(1e-12)
        model = state.model
        keep = (score <= self.prune_score_threshold) & (
            model.opacities.detach() >= self.prune_score_opacity
        )
        n_pruned = int((~keep).sum().item())
        if n_pruned:
            state.replace_model(model.select(keep), keep.nonzero(as_tuple=True)[0])
        return n_pruned

    def step(
        self, state: GaussianTrainingState, step: int, lr_means: float
    ) -> str | None:
        message = super().step(state, step, lr_means)
        if (
            self.prune_score_start < step < self.prune_score_stop
            and step % self.prune_score_interval == 0
        ):
            n = self.multi_view_prune(state)
            line = f"multi-view prune @ {step}: -{n} (n={state.model.num_points})"
            message = f"{message}; {line}" if message else line
        return message


# Copies a gaussian is relocated or split into are capped here, as in the
# reference implementation: beyond it the alternating sum in
# relocation_scale_coefficient loses all precision.
MCMC_MAX_COPIES = 51


def relocation_opacity_and_scale(
    opacities: torch.Tensor,  # (K,) opacity of each sampled gaussian
    scales: torch.Tensor,  # (K, A) its scales
    copies: torch.Tensor,  # (K,) int, how many gaussians it is shared between
) -> tuple[torch.Tensor, torch.Tensor]:
    """Opacity and scales for each of `copies` gaussians that replace one.

    The MCMC paper's relocation rule (its Eq. 9): `n` copies of a gaussian
    with opacity `o` and covariance `S` stacked on top of each other should
    render like the original. Each copy gets opacity
    `o' = 1 - (1 - o)^(1/n)`, so their composited opacity at the centre is
    `o` again, and its scales are multiplied by `o / D` with

        D = sum_{i=1..n} sum_{k=0..i-1} C(i-1, k) (-1)^k o'^(k+1) / sqrt(k+1)

    which keeps the copies' summed footprint the same as the original's.
    The double sum collapses (hockey-stick identity) to
    `sum_{k=1..n} C(n, k) (-1)^(k-1) o'^k / sqrt(k)`, evaluated here in
    float64 on the CPU: it alternates, and float32 loses it for n above ~20.
    """
    n = copies.clamp(1, MCMC_MAX_COPIES).cpu().double()
    o = opacities.detach().cpu().double()
    new_o = 1.0 - (1.0 - o) ** (1.0 / n)

    k = torch.arange(1, MCMC_MAX_COPIES + 1, dtype=torch.float64)  # (M,)
    nn_, kk = n[:, None], k[None, :]
    log_binom = (
        torch.lgamma(nn_ + 1) - torch.lgamma(kk + 1) - torch.lgamma(nn_ - kk + 1)
    ).where(kk <= nn_, torch.zeros(()))
    terms = (
        log_binom.exp() * (-1.0) ** (kk - 1) * new_o[:, None] ** kk / kk.sqrt()
    ).where(kk <= nn_, torch.zeros(()))
    coeff = o / terms.sum(dim=1)

    device, dtype = opacities.device, opacities.dtype
    new_scales = scales * coeff.to(dtype).to(device)[:, None]
    return new_o.to(dtype).to(device), new_scales


@torch.no_grad()
def _zero_moments(state: GaussianTrainingState, index: torch.Tensor) -> None:
    """Zeroes the Adam moments of the gaussians at `index`, in place."""
    for group in state.optimizer.param_groups:
        for p in group["params"]:
            st = state.optimizer.state.get(p)
            if not st:
                continue
            for key in ("exp_avg", "exp_avg_sq"):
                if key in st and st[key].shape[0] == p.shape[0]:
                    st[key][index] = 0.0


@dataclass
class MCMCStrategy(Strategy):
    """3DGS as Markov Chain Monte Carlo: a fixed budget of gaussians.

    Every `refine_interval` steps between `refine_start` and
    `refine_stop`, gaussians at or below `min_opacity` are moved onto live
    ones drawn in proportion to opacity, each drawn gaussian sharing its
    opacity and scale with its new copies (relocation_opacity_and_scale);
    then the model grows by `grow_rate` of its size, drawing the new
    gaussians the same way, until it reaches `cap_max`. Nothing is ever
    pruned, and opacities are never reset.

    Every step, positions get noise shaped by each gaussian's own
    covariance and gated to the near-transparent ones (the gate is 0.62 at
    opacity 0, 0.5 at 0.005 and 0.011 at 0.05), scaled by
    the means' learning rate x `noise_lr`. That is the "MCMC" part: dead
    gaussians wander until the loss gives them a reason to stay.

    The loss gets `opacity_reg x mean(opacity) + scale_reg x mean(scale)`,
    which pushes unneeded gaussians towards transparency so relocation can
    reuse them.

    Every gaussian is updated every step (`optimizer_mask`), as the
    reference's plain Adam does, not just the visible ones. MCMC depends
    on it: the regularisation is what drives unneeded
    gaussians below `min_opacity` so they get relocated, and the noise
    pushes near-transparent gaussians around. With visible-only updates, a
    gaussian the noise pushes out of every camera's view never sees the
    regularisation again, so it is never relocated and keeps drifting.
    The first 8-scene run, sparse, left 42% of mic's budget (94k
    gaussians) beyond the scene, up to 23 km from the object.

    Defaults are the reference implementation's. `noise_lr` multiplies
    the means' learning rate, so it should be rescaled if that rate
    differs from the reference's 1.6e-4 x scene extent.
    """

    cap_max: int = 1_000_000
    grow_rate: float = 0.05
    min_opacity: float = 0.005
    refine_start: int = 500
    refine_stop: int = 25_000
    refine_interval: int = 100
    noise_lr: float = 5e5
    opacity_reg: float = 0.01
    scale_reg: float = 0.01

    def optimizer_mask(self, visible: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(visible)

    def regularization(self, model: SplatModel) -> torch.Tensor | float:
        reg = 0.0
        if self.opacity_reg:
            reg = reg + self.opacity_reg * model.opacities.mean()
        if self.scale_reg:
            reg = reg + self.scale_reg * model.scales.mean()
        return reg

    def step(
        self, state: GaussianTrainingState, step: int, lr_means: float
    ) -> str | None:
        message = None
        if (
            self.refine_start < step < self.refine_stop
            and step % self.refine_interval == 0
        ):
            n_relocated = self.relocate(state)
            n_added = self.grow(state)
            message = f"mcmc: relocated {n_relocated}, added {n_added}"
            state.reset_accumulators()
        self.inject_noise(state.model, lr_means)
        if step % SORT_INTERVAL == 0:
            state.sort_by_position()
        return message

    def _sample(self, model: SplatModel, candidates: torch.Tensor, n: int):
        """`n` indices drawn from `candidates` in proportion to opacity."""
        probs = model.opacities.detach()[candidates]
        drawn = torch.multinomial(probs, n, replacement=True)
        return candidates[drawn]

    @torch.no_grad()
    def _share(self, model: SplatModel, sampled: torch.Tensor, extra: torch.Tensor):
        """Gives each sampled gaussian its post-relocation opacity and scale.

        `extra[i]` is how many new copies `sampled[i]`'s gaussian gets in
        total across this draw; it is shared between 1 + extra gaussians.
        """
        new_o, new_s = relocation_opacity_and_scale(
            model.opacities[sampled], model.scales[sampled], extra + 1
        )
        new_o = new_o.clamp(self.min_opacity, 1.0 - torch.finfo(new_o.dtype).eps)
        model.raw_opacities.data[sampled] = logit(new_o)
        model.raw_scales.data[sampled] = new_s.log()

    @torch.no_grad()
    def relocate(self, state: GaussianTrainingState) -> int:
        """Moves every dead gaussian onto a live one; returns how many."""
        model = state.model
        dead = model.opacities <= self.min_opacity
        n_dead = int(dead.sum())
        alive_idx = (~dead).nonzero(as_tuple=True)[0]
        if n_dead == 0 or alive_idx.numel() == 0:
            return 0
        dead_idx = dead.nonzero(as_tuple=True)[0]
        sampled = self._sample(model, alive_idx, n_dead)
        counts = torch.bincount(sampled, minlength=model.num_points)
        self._share(model, sampled, counts[sampled])
        for name, value in model.raw_rows().items():
            getattr(model, name).data[dead_idx] = value[sampled]
        # As the reference: the drawn sources restart their moments, the
        # overwritten dead rows keep theirs.
        _zero_moments(state, sampled)
        return n_dead

    @torch.no_grad()
    def grow(self, state: GaussianTrainingState) -> int:
        """Adds `grow_rate` x N gaussians, up to `cap_max`; returns how many."""
        model = state.model
        n = model.num_points
        n_new = max(0, min(self.cap_max, int((1.0 + self.grow_rate) * n)) - n)
        if n_new == 0:
            return 0
        sampled = self._sample(model, torch.arange(n, device=model.means.device), n_new)
        counts = torch.bincount(sampled, minlength=n)
        self._share(model, sampled, counts[sampled])
        _zero_moments(state, sampled)
        rows = model.raw_rows()
        new_model = model.with_rows(
            {k: torch.cat([v, v[sampled]]) for k, v in rows.items()}
        )
        source = torch.cat(
            [
                torch.arange(n, device=model.means.device),
                torch.full((n_new,), NEW_GAUSSIAN, device=model.means.device),
            ]
        )
        parent = torch.cat([torch.arange(n, device=model.means.device), sampled])
        state.replace_model(new_model, source, parent)
        return n_new

    @torch.no_grad()
    def inject_noise(self, model: SplatModel, lr_means: float) -> None:
        """Covariance-shaped position noise on near-transparent gaussians."""
        if not self.noise_lr:
            return
        perturb_positions(model, lr_means * self.noise_lr)


@torch.no_grad()
def perturb_positions(
    model: SplatModel, scaler: float, noise: torch.Tensor | None = None
) -> None:
    """Moves every mean by `R diag(s^2) R^T (noise x gate x scaler)`, in place.

    `gate = sigmoid(100 ((1 - opacity) - 0.995))` keeps the move to the
    near-transparent gaussians. `noise` defaults to fresh standard normals.
    On MPS this is one fused kernel (kernels/mcmc.metal) drawing its own
    normals from a per-call seed taken from torch's CPU generator, so
    `torch.manual_seed` still makes runs repeatable; elsewhere, or when the
    model's tensors are not contiguous, the PyTorch formula below.
    """
    means = model.means
    if means.device.type == "mps" and all(
        t.is_contiguous()
        for t in (means, model.raw_quats, model.raw_scales, model.raw_opacities)
    ):
        from metalsplat.kernels import load as load_kernel

        n = means.shape[0]
        if n == 0:
            return
        seed0, seed1 = (int(v) for v in torch.randint(0, 2**31, (2,)))
        noise_in = means if noise is None else noise.to(means).contiguous()
        load_kernel("mcmc").mcmc_perturb_positions(
            means.data, model.raw_quats.data, model.raw_scales.data,
            model.raw_opacities.data, noise_in, noise is not None, n,
            model.raw_scales.shape[1], seed0, seed1, float(scaler),
            threads=n,
        )  # fmt: skip
        return
    perturb_positions_torch(model, scaler, noise)


@torch.no_grad()
def perturb_positions_torch(
    model: SplatModel, scaler: float, noise: torch.Tensor | None = None
) -> None:
    """The PyTorch formula `perturb_positions` fuses; the reference for its tests."""
    rot = quat_to_rotmat(model.quats.detach())  # (N, 3, 3)
    scales = model.scales.detach()
    if scales.shape[1] == 2:  # 2DGS: no extent along the normal
        scales = torch.cat([scales, torch.zeros_like(scales[:, :1])], dim=1)
    covars = rot @ torch.diag_embed(scales**2) @ rot.transpose(1, 2)
    # 1 / (1 + exp(-k (x - x0))) on x = 1 - opacity, k = 100, x0 = 0.995.
    gate = torch.sigmoid(100.0 * ((1.0 - model.opacities.detach()) - 0.995))
    if noise is None:
        noise = torch.randn_like(model.means)
    noise = noise * gate[:, None] * scaler
    model.means.data += torch.einsum("nij,nj->ni", covars, noise)


def mcmc_noise_lr_for(means_lr: float, scene_extent: float) -> float:
    """`noise_lr` giving the reference's absolute noise at `means_lr`.

    The reference scales its noise by `1.6e-4 x extent x 5e5`; a trainer
    with a different means learning rate keeps that by passing this.
    """
    return 5e5 * 1.6e-4 * scene_extent / means_lr


__all__ = [
    "MCMC_MAX_COPIES",
    "DefaultStrategy",
    "FastGSStrategy",
    "MCMCStrategy",
    "Strategy",
    "mcmc_noise_lr_for",
    "perturb_positions",
    "relocation_opacity_and_scale",
]
