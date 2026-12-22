"""torch.autograd.Function wrapping the fused Metal normal-consistency loss
(metalsplat.kernels.normal_consistency). Matches
metalsplat.losses._normal_consistency_torch in value and in its gradients for
the rendered normal and depth; tests/test_losses.py checks both.
"""

from __future__ import annotations

import torch

from metalsplat.kernels import load as load_kernel


class FusedNormalConsistency(torch.autograd.Function):
    @staticmethod
    def forward(ctx, normal, depth, alpha, R_wc, fx, fy, cx, cy):
        h, w = depth.shape
        rwc = R_wc.to(depth).reshape(9).contiguous()
        intrinsics = [float(fx), float(fy), float(cx), float(cy)]
        maps = (normal.contiguous(), depth.contiguous(), alpha.contiguous(), rwc)
        out = torch.empty(h - 2, w - 2, device=depth.device, dtype=torch.float32)
        load_kernel("normal_consistency").normal_consistency_forward(
            *maps, intrinsics, w, out, threads=(w - 2, h - 2)
        )
        ctx.save_for_backward(*maps)
        ctx.intrinsics = intrinsics
        return out.mean()

    @staticmethod
    def backward(ctx, grad_out):
        normal, depth = ctx.saved_tensors[:2]
        h, w = depth.shape
        # On device: reading the upstream gradient back would stall the CPU.
        scale = (grad_out.reshape(1) / ((h - 2) * (w - 2))).float().contiguous()
        d_normal, d_depth = torch.empty_like(normal), torch.empty_like(depth)
        d_alpha = torch.empty_like(depth)
        load_kernel("normal_consistency").normal_consistency_backward(
            *ctx.saved_tensors, ctx.intrinsics, w, h, scale, d_normal, d_depth, d_alpha,
            threads=(w, h),
        )  # fmt: skip
        return d_normal, d_depth, d_alpha, None, None, None, None, None
