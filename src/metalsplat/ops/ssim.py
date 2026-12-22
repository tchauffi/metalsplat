"""torch.autograd.Function wrapping the fused Metal SSIM kernels
(metalsplat.kernels.ssim). Matches metalsplat.losses._ssim_torch -- the
five-conv2d PyTorch version -- in value and in its gradient with respect to
`pred`; tests/test_ssim_kernel.py checks both.

Only `pred` gets a gradient: the training loss compares a render against a
fixed photo. metalsplat.losses.ssim falls back to the PyTorch version when
`target` requires grad, or off MPS.
"""

from __future__ import annotations

import functools

import torch

from metalsplat.kernels import load as load_kernel


@functools.cache
def _window(window_size: int, sigma: float, device: str) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    return (g / g.sum()).to(device)


class FusedSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target, window_size: int, sigma: float):
        H, W, C = pred.shape
        x = pred.contiguous()
        y = target.contiguous()
        window = _window(window_size, sigma, str(pred.device))
        radius = window_size // 2
        want_grad = bool(ctx.needs_input_grad[0])

        lib = load_kernel("ssim")
        moments = torch.empty(5, H, W, C, device=pred.device, dtype=torch.float32)
        lib.ssim_forward_h(x, y, window, H, W, C, radius, moments, threads=H * W)
        ssim_map = torch.empty(H, W, C, device=pred.device, dtype=torch.float32)
        partials = (
            torch.empty(3, H, W, C, device=pred.device, dtype=torch.float32)
            if want_grad
            else ssim_map  # a placeholder binding; the kernel never writes it
        )
        lib.ssim_forward_v(
            moments, window, H, W, C, radius, want_grad, ssim_map, partials,
            threads=H * W,
        )  # fmt: skip

        if want_grad:
            ctx.save_for_backward(x, y, partials)
            ctx.radius = radius
            ctx.window_key = (window_size, sigma)
        return ssim_map.mean()

    @staticmethod
    def backward(ctx, grad_out):
        x, y, partials = ctx.saved_tensors
        H, W, C = x.shape
        window = _window(*ctx.window_key, str(x.device))
        # Stays on device: reading grad_out back with .item() would stall
        # the CPU on the GPU every step.
        scale = (grad_out.reshape(1) / (H * W * C)).to(torch.float32).contiguous()

        lib = load_kernel("ssim")
        blurred = torch.empty_like(partials)
        lib.ssim_backward_h(
            partials, window, H, W, C, ctx.radius, blurred, threads=H * W
        )
        d_x = torch.empty_like(x)
        lib.ssim_backward_v(
            blurred, x, y, window, scale, H, W, C, ctx.radius, d_x, threads=H * W
        )
        return d_x, None, None, None


# The tiled kernels hold a 16x16 tile plus its halo in threadgroup memory,
# sized for this radius (the standard 11-pixel window); wider windows use
# the four-pass kernels.
_TILE = 16
_MAX_TILED_RADIUS = 5


class SSIMAndL1(torch.autograd.Function):
    """(mean SSIM, mean |pred - target|) from one tiled kernel each way."""

    @staticmethod
    def forward(ctx, pred, target, window_size: int, sigma: float):
        H, W, C = pred.shape
        x, y = pred.contiguous(), target.contiguous()
        window = _window(window_size, sigma, str(pred.device))
        radius = window_size // 2
        want_grad = bool(ctx.needs_input_grad[0])
        tiles = ((W + _TILE - 1) // _TILE, (H + _TILE - 1) // _TILE)
        tile_sums = torch.empty(tiles[0] * tiles[1], 2, device=x.device)
        partials = (
            torch.empty(3, H, W, C, device=x.device)
            if want_grad
            else tile_sums  # a placeholder binding; the kernel never writes it
        )
        load_kernel("ssim").ssim_l1_forward(
            x, y, window, H, W, C, radius, want_grad, partials, tile_sums,
            threads=(tiles[0] * _TILE, tiles[1] * _TILE), group_size=(_TILE, _TILE),
        )  # fmt: skip
        if want_grad:
            ctx.save_for_backward(x, y, partials)
            ctx.radius = radius
            ctx.window_key = (window_size, sigma)
        means = tile_sums.sum(dim=0) / (H * W * C)
        return means[0], means[1]

    @staticmethod
    def backward(ctx, grad_ssim, grad_l1):
        x, y, partials = ctx.saved_tensors
        H, W, C = x.shape
        window = _window(*ctx.window_key, str(x.device))
        # On device: reading the upstream gradients back would stall the CPU.
        scales = (torch.stack([grad_ssim, grad_l1]) / (H * W * C)).float().contiguous()
        d_x = torch.empty_like(x)
        tiles = ((W + _TILE - 1) // _TILE, (H + _TILE - 1) // _TILE)
        load_kernel("ssim").ssim_l1_backward(
            partials, x, y, window, scales, H, W, C, ctx.radius, d_x,
            threads=(tiles[0] * _TILE, tiles[1] * _TILE), group_size=(_TILE, _TILE),
        )  # fmt: skip
        return d_x, None, None, None


def _check(pred, target, window_size):
    if pred.dim() != 3 or pred.shape != target.shape:
        raise ValueError(
            f"pred and target must both be (H, W, C), got {tuple(pred.shape)} "
            f"and {tuple(target.shape)}"
        )
    if pred.dtype != torch.float32 or target.dtype != torch.float32:
        raise TypeError("fused_ssim needs float32 images")
    if window_size % 2 != 1:
        raise ValueError(f"window_size must be odd, got {window_size}")


def fused_ssim_and_l1(
    pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean SSIM, mean |pred - target|) of (H, W, C) float32 MPS images,
    both differentiable in `pred`: the two terms of the 3DGS training loss,
    computed together. Windows wider than 11 pixels use the four-pass SSIM
    kernels and a PyTorch L1."""
    _check(pred, target, window_size)
    if window_size // 2 <= _MAX_TILED_RADIUS:
        return SSIMAndL1.apply(pred, target, window_size, float(sigma))
    ssim = FusedSSIM.apply(pred, target, window_size, float(sigma))
    return ssim, (pred - target).abs().mean()


def fused_ssim(
    pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5
) -> torch.Tensor:
    """Mean SSIM of (H, W, C) float32 MPS images; differentiable in `pred`."""
    _check(pred, target, window_size)
    if window_size // 2 <= _MAX_TILED_RADIUS:
        return SSIMAndL1.apply(pred, target, window_size, float(sigma))[0]
    return FusedSSIM.apply(pred, target, window_size, float(sigma))
