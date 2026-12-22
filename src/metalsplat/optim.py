"""Carrying optimizer state across changes in gaussian count.

Densification, seeding and pruning all rebuild the GaussianModel, which
produces new nn.Parameter objects. An optimizer built over the old
parameters cannot be reused, so the obvious thing -- constructing a fresh
one -- is what this package used to do. That silently throws away Adam's
per-parameter moment estimates for *every* gaussian, not just the ones
that changed, and resets the step counter so bias correction starts over.

That matters far more than it looks. On the garden scene those three
operations fired 65 times in a 5000-step run, once every 77 steps, while
Adam's second moment with beta2=0.999 has an effective averaging window of
about a thousand steps. The optimizer therefore spends the entire run in
its warmup transient and never reaches a steady state.

`migrate_optimizer_state` fixes that by copying the moment tensors across,
row-selected to follow the gaussians. It mirrors what the reference 3DGS
implementation does in its `cat_tensors_to_optimizer` / `_prune_optimizer`
helpers.
"""

from __future__ import annotations

import torch

# Source index for a gaussian that did not exist before this operation, and
# so starts with zeroed optimizer state.
NEW_GAUSSIAN = -1


def _select(state: torch.Tensor, source_index: torch.Tensor) -> torch.Tensor:
    """Rows of `state` picked by `source_index`, zeros where the index is -1."""
    out = state.new_zeros(source_index.shape[0], *state.shape[1:])
    existing = source_index >= 0
    if bool(existing.any()):
        out[existing] = state[source_index[existing]]
    return out


@torch.no_grad()
def migrate_optimizer_state(
    old_optimizer: torch.optim.Optimizer,
    new_optimizer: torch.optim.Optimizer,
    source_index: torch.Tensor,
) -> torch.optim.Optimizer:
    """Copies Adam moments from `old_optimizer` onto `new_optimizer`.

    `source_index` is (n_after,) int64: for each gaussian in the new model,
    the index it came from in the old one, or NEW_GAUSSIAN (-1) for a
    gaussian that has just been created and should start from zero.

    The two optimizers must have the same group layout and the same
    parameter ordering within each group -- build `new_optimizer` with the
    same factory that built the old one and that holds. Returns
    `new_optimizer` for convenience.

    Parameters whose first dimension is not the gaussian count (there are
    none today, but a future global parameter would be one) are copied
    across unchanged rather than row-selected.
    """
    if len(old_optimizer.param_groups) != len(new_optimizer.param_groups):
        raise ValueError(
            "optimizer group layout changed: "
            f"{len(old_optimizer.param_groups)} -> {len(new_optimizer.param_groups)} groups"
        )

    n_before_expected = None
    for g_old, g_new in zip(old_optimizer.param_groups, new_optimizer.param_groups):
        if len(g_old["params"]) != len(g_new["params"]):
            raise ValueError(
                "optimizer group layout changed: differing parameter counts"
            )

        for p_old, p_new in zip(g_old["params"], g_new["params"]):
            state = old_optimizer.state.get(p_old)
            if not state or "exp_avg" not in state:
                continue  # never stepped; nothing to carry

            if n_before_expected is None:
                n_before_expected = state["exp_avg"].shape[0]

            migrated = {}
            for key in ("exp_avg", "exp_avg_sq"):
                tensor = state[key]
                if (
                    tensor.shape[0] == n_before_expected
                    and p_new.shape[0] == source_index.shape[0]
                ):
                    migrated[key] = _select(tensor, source_index)
                else:
                    migrated[key] = tensor.clone()
            # Keep the step count: resetting it restarts Adam's bias
            # correction, which is half the reason the rebuild hurt.
            step = state.get("step")
            if step is not None:
                migrated["step"] = step.clone() if torch.is_tensor(step) else step
            for key, value in state.items():
                migrated.setdefault(key, value)

            new_optimizer.state[p_new] = migrated

    return new_optimizer


class SparseAdam(torch.optim.Optimizer):
    """Adam that only updates gaussians visible in the current step.

    Each training step here renders one random camera view, so only a
    fraction of gaussians receive a real (non-zero) gradient -- the rest are
    simply out of frame. Dense `torch.optim.Adam` still "updates" every one
    of them every step: with a zero gradient that reduces to
    `exp_avg *= beta1`, `exp_avg_sq *= beta2`, which decays a gaussian's
    momentum toward zero purely because it wasn't sampled this step, not
    because the loss says it should move less. A gaussian that is only
    visible in, say, 5% of views spends 95% of training having its state
    quietly erased.

    This mirrors the reference 3DGS implementation's `SparseGaussianAdam`
    (there a fused CUDA kernel; here plain PyTorch since this project targets
    MPS). `step(visible)` applies the usual Adam update to rows where
    `visible` is True and leaves every other row -- parameter and moments
    alike -- untouched, as if the step had not happened for it. The step
    counter still advances every call regardless of `visible`, so bias
    correction reflects elapsed training steps, matching the reference.

    A param group may carry an optional `lr_scale` tensor, broadcast against
    each parameter's trailing dimensions, to give parts of one tensor
    different learning rates. The reference trains SH as two tensors --
    DC at `lr` and the higher bands at `lr / 20` -- while this package keeps
    them in one `raw_sh`; `sh_lr_scale` builds the matching multiplier.

    A param group may also carry `rest_interval` (default 1), for an
    (N, K, C) SH parameter: the DC coefficient is updated every step and the
    higher bands only every `rest_interval` steps, at that many times the
    learning rate and with bias correction counting their own updates (the
    schedule of Taming 3DGS, arXiv 2406.15643). They then learn from one view
    in `rest_interval`: steps are faster, at some cost in quality.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        fused: bool = True,
    ):
        defaults = {"lr": lr, "betas": betas, "eps": eps}
        super().__init__(params, defaults)
        self.fused = fused

    @torch.no_grad()
    def step(self, visible: torch.Tensor) -> None:  # type: ignore[override]
        """`visible`: (N,) bool, True for gaussians rendered this step.

        Every parameter's first dimension must be the gaussian count N.

        On MPS each parameter is updated by one fused Metal kernel
        (kernels/adam.metal) that reads the mask directly. The PyTorch path
        below -- gather the visible rows, update, scatter back -- launched
        ~15 small ops per parameter plus a nonzero() that stalls the CPU on
        the GPU, which made the optimizer ~25% of a training step on a 24k
        gaussian model. Both paths do the same arithmetic; `fused=False` at
        construction forces the PyTorch one.
        """
        idx = None  # visible row indices, computed lazily for the torch path
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr_scale = group.get("lr_scale")
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.shape[0] != visible.shape[0]:
                    raise ValueError(
                        "SparseAdam requires every parameter's first "
                        f"dimension to be the gaussian count: {p.shape[0]} "
                        f"!= {visible.shape[0]}"
                    )

                state = self.state[p]
                if len(state) == 0:
                    # A CPU scalar: bias correction is computed on the host
                    # every step, and a device counter would need a GPU
                    # readback to do that.
                    state["step"] = torch.zeros(())
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                elif state["step"].device.type != "cpu":
                    state["step"] = state["step"].cpu()

                state["step"] += 1
                step = float(state["step"])
                # (span of dim 1, lr factor, updates so far); None = all of it.
                interval = self._rest_interval(group, p)
                parts = [(None, 1, step)]
                if interval > 1:
                    parts = [((0, 1), 1, step)]
                    if step % interval == 0:
                        rest = (1, p.shape[1])
                        parts.append((rest, interval, step / interval))

                fused = (
                    self.fused and p.device.type == "mps" and p.dtype == torch.float32
                )
                if not fused and idx is None:
                    idx = visible.nonzero(as_tuple=True)[0]
                for span, lr_factor, updates in parts:
                    apply, rows = (
                        (self._step_fused, visible)
                        if fused
                        else (self._step_torch, idx)
                    )
                    apply(
                        p, state, rows, lr_scale,
                        lr * lr_factor / (1 - beta1**updates),
                        1 - beta2**updates, beta1, beta2, eps, span,
                    )  # fmt: skip

    @staticmethod
    def _rest_interval(group: dict, p: torch.Tensor) -> int:
        interval = int(group.get("rest_interval", 1))
        if interval < 1:
            raise ValueError(f"rest_interval must be at least 1, got {interval}")
        # Without a coefficient dimension above DC there is nothing to defer.
        return interval if p.dim() == 3 and p.shape[1] > 1 else 1

    def updates_rest(self) -> bool:
        """Whether the next `step` updates the SH bands above DC. Pass it as
        `render(sh_rest_grad=...)` to skip their gradient when it does not."""
        for group in self.param_groups:
            for p in group["params"]:
                interval = self._rest_interval(group, p)
                step = float(self.state[p]["step"]) if p in self.state else 0.0
                if interval > 1 and (step + 1) % interval != 0:
                    return False
        return True

    @staticmethod
    def _step_torch(
        p, state, idx, lr_scale, step_size, bias_correction2, beta1, beta2, eps, span
    ) -> None:
        grad, exp_avg, exp_avg_sq = p.grad, state["exp_avg"], state["exp_avg_sq"]
        if span is not None:
            part = slice(*span)
            if lr_scale is not None:
                lr_scale = torch.as_tensor(lr_scale).expand(p.shape[1:])[part]
            p, grad = p[:, part], grad[:, part]
            exp_avg, exp_avg_sq = exp_avg[:, part], exp_avg_sq[:, part]
        grad = grad.index_select(0, idx)
        avg = exp_avg.index_select(0, idx).mul_(beta1).add_(grad, alpha=1 - beta1)
        avg_sq = (
            exp_avg_sq.index_select(0, idx)
            .mul_(beta2)
            .addcmul_(grad, grad, value=1 - beta2)
        )
        exp_avg.index_copy_(0, idx, avg)
        exp_avg_sq.index_copy_(0, idx, avg_sq)

        denom = (avg_sq / bias_correction2).sqrt_().add_(eps)
        update = avg.div(denom).mul_(step_size)
        if lr_scale is not None:
            update.mul_(lr_scale)
        p.index_copy_(0, idx, p.index_select(0, idx) - update)

    @staticmethod
    def _step_fused(
        p,
        state,
        visible,
        lr_scale,
        step_size,
        bias_correction2,
        beta1,
        beta2,
        eps,
        span,
    ) -> None:
        from metalsplat.kernels import load as load_kernel

        n = p.shape[0]
        total = p.numel()
        if total == 0:
            return
        d = total // n
        first, end = 0, d
        if span is not None:
            width = d // p.shape[1]
            first, end = span[0] * width, span[1] * width
        # The kernel writes these in place, so they must be the very tensors
        # the caller holds, not contiguous copies of them.
        for name, t in (
            ("param", p),
            ("exp_avg", state["exp_avg"]),
            ("exp_avg_sq", state["exp_avg_sq"]),
        ):
            if not t.is_contiguous():
                raise ValueError(f"SparseAdam's fused step needs a contiguous {name}")
        grad = p.grad.contiguous()
        mask = visible.to(device=p.device, dtype=torch.bool).contiguous()

        if lr_scale is not None:
            # Broadcast to one multiplier per element of a gaussian's row,
            # cached on the state (it only changes with the parameter shape).
            cached = state.get("_lr_scale_flat")
            if cached is None or cached.numel() != d:
                cached = (
                    torch.as_tensor(lr_scale, dtype=torch.float32)
                    .to(p.device)
                    .expand(p.shape[1:])
                    .contiguous()
                    .reshape(d)
                )
                state["_lr_scale_flat"] = cached
            scale, has_scale = cached, True
        else:
            scale, has_scale = grad, False  # a placeholder binding, never read

        load_kernel("adam").sparse_adam_step(
            p, grad, state["exp_avg"], state["exp_avg_sq"], mask, scale,
            has_scale, d, first, end - first, float(step_size), float(bias_correction2),
            float(beta1), float(beta2), float(eps),
            threads=n * (end - first),
        )  # fmt: skip


def sh_lr_scale(raw_sh: torch.Tensor, rest_factor: float = 1.0 / 20.0) -> torch.Tensor:
    """(K, 1) `lr_scale` for a `raw_sh` param group: 1 for the DC
    coefficient, `rest_factor` for every higher band, matching the
    reference's `feature_lr` / `feature_lr / 20` split.
    """
    scale = torch.full(
        (raw_sh.shape[1], 1), rest_factor, device=raw_sh.device, dtype=raw_sh.dtype
    )
    scale[0] = 1.0
    return scale
