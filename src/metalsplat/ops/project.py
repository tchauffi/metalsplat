"""torch.autograd.Function wrapping the Metal projection kernels
(metalsplat.kernels.project). Forward/backward math matches
metalsplat.reference.project_ref exactly -- that module is validated
against this one in tests/test_project.py.
"""

from __future__ import annotations

import torch

from metalsplat.kernels import load as load_kernel
from metalsplat.ops._validate import check_float32, check_shape, require_mps


class ProjectGaussians(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means: torch.Tensor,  # (N, 3)
        scales: torch.Tensor,  # (N, 3), positive
        quats: torch.Tensor,  # (N, 4), unit, (w, x, y, z)
        R_wc: torch.Tensor,  # (3, 3)
        t_wc: torch.Tensor,  # (3,)
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        img_width: int,
        img_height: int,
        near: float = 0.2,
        eps2d: float = 0.3,
        raw_params: bool = False,
    ):
        n = means.shape[0]
        device = means.device
        means_c = means.contiguous()
        scales_c = scales.contiguous()
        quats_c = quats.contiguous()
        rwc_flat = R_wc.to(device=device, dtype=torch.float32).contiguous().reshape(-1)
        twc = t_wc.to(device=device, dtype=torch.float32).contiguous()

        means2d = torch.empty(n, 2, device=device, dtype=torch.float32)
        depths = torch.empty(n, device=device, dtype=torch.float32)
        conics = torch.empty(n, 3, device=device, dtype=torch.float32)
        radii = torch.empty(n, device=device, dtype=torch.float32)
        valid = torch.empty(n, device=device, dtype=torch.float32)
        compensations = torch.empty(n, device=device, dtype=torch.float32)

        if n > 0:
            lib = load_kernel("project")
            lib.project_forward(
                means_c,
                scales_c,
                quats_c,
                rwc_flat,
                twc,
                float(fx),
                float(fy),
                float(cx),
                float(cy),
                float(img_width),
                float(img_height),
                float(near),
                float(eps2d),
                int(raw_params),
                means2d,
                depths,
                conics,
                radii,
                valid,
                compensations,
                threads=n,
            )

        ctx.save_for_backward(means_c, scales_c, quats_c, rwc_flat, twc, valid)
        ctx.fx, ctx.fy, ctx.cx, ctx.cy = fx, fy, cx, cy
        ctx.img_width, ctx.img_height = img_width, img_height
        ctx.near, ctx.eps2d = near, eps2d
        ctx.raw_params = raw_params
        ctx.n = n
        # Integer radii and a 0/1 flag: structural, never differentiated.
        ctx.mark_non_differentiable(radii, valid)
        return means2d, depths, conics, radii, valid, compensations

    @staticmethod
    def backward(
        ctx,
        grad_means2d,
        grad_depths,
        grad_conics,
        grad_radii,
        grad_valid,
        grad_compensations,
    ):
        means, scales, quats, rwc_flat, twc, valid = ctx.saved_tensors
        n = ctx.n
        device = means.device

        # The kernel writes every entry (zeros for culled gaussians).
        d_means = torch.empty(n, 3, device=device, dtype=torch.float32)
        d_scales = torch.empty(n, 3, device=device, dtype=torch.float32)
        d_quats = torch.empty(n, 4, device=device, dtype=torch.float32)

        if n > 0:
            lib = load_kernel("project")
            lib.project_backward(
                means,
                scales,
                quats,
                rwc_flat,
                twc,
                float(ctx.fx),
                float(ctx.fy),
                float(ctx.cx),
                float(ctx.cy),
                float(ctx.img_width),
                float(ctx.img_height),
                float(ctx.near),
                float(ctx.eps2d),
                int(ctx.raw_params),
                valid,
                grad_means2d.contiguous(),
                grad_conics.contiguous(),
                grad_compensations.contiguous(),
                d_means,
                d_scales,
                d_quats,
                threads=n,
            )

        return (
            d_means,
            d_scales,
            d_quats,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def project_gaussians(
    means: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    R_wc: torch.Tensor,
    t_wc: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_width: int,
    img_height: int,
    near: float = 0.2,
    eps2d: float = 0.3,
):
    """Project 3D gaussians to 2D screen space using the Metal kernels.

    Returns (means2d, depths, conics, radii, valid, compensation) -- see
    metalsplat.reference.project_ref.ProjectionResult for field semantics.
    """
    device = means.device
    n = means.shape[0]
    require_mps("means", device)
    check_float32("means", means, (n, 3), device)
    check_float32("scales", scales, (n, 3), device)
    check_float32("quats", quats, (n, 4), device)
    check_shape("R_wc", R_wc, (3, 3))
    check_shape("t_wc", t_wc, (3,))
    return ProjectGaussians.apply(
        means,
        scales,
        quats,
        R_wc,
        t_wc,
        fx,
        fy,
        cx,
        cy,
        img_width,
        img_height,
        near,
        eps2d,
    )


def project_raw_gaussians(
    means: torch.Tensor,
    raw_scales: torch.Tensor,
    raw_quats: torch.Tensor,
    R_wc: torch.Tensor,
    t_wc: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    img_width: int,
    img_height: int,
    near: float = 0.2,
    eps2d: float = 0.3,
):
    """`project_gaussians` on a SplatModel's raw parameters: the kernels
    apply scale = exp(raw_scales) and quat = normalize(raw_quats) (as
    SplatModel.scales/.quats do) themselves, and gradients come back for
    the raw tensors. Same outputs as projecting the activated ones.
    """
    device = means.device
    n = means.shape[0]
    require_mps("means", device)
    check_float32("means", means, (n, 3), device)
    check_float32("raw_scales", raw_scales, (n, 3), device)
    check_float32("raw_quats", raw_quats, (n, 4), device)
    check_shape("R_wc", R_wc, (3, 3))
    check_shape("t_wc", t_wc, (3,))
    return ProjectGaussians.apply(
        means, raw_scales, raw_quats, R_wc, t_wc, fx, fy, cx, cy,
        img_width, img_height, near, eps2d, True,
    )  # fmt: skip
