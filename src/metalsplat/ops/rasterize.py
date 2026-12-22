"""torch.autograd.Function wrapping the Metal tile-based rasterizer
(metalsplat.kernels.rasterize). Forward/backward math matches
metalsplat.reference.rasterize_ref exactly -- validated against it in
tests/test_rasterize.py.
"""

from __future__ import annotations

import torch

from metalsplat.kernels import load as load_kernel
from metalsplat.kernels import load_tile_kernel
from metalsplat.ops._validate import (
    check_accumulator,
    check_float32,
    check_shape,
    kernel_background,
    require_mps,
)
from metalsplat.ops.tiling import DEFAULT_TILE_SIZE, bin_and_sort_gaussians


class _RasterizeGaussiansImpl(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means2d: torch.Tensor,  # (N, 2)
        conics: torch.Tensor,  # (N, 3)
        opacities: torch.Tensor,  # (N,)
        colors: torch.Tensor,  # (N, 3)
        depths: torch.Tensor,  # (N,) camera-space z, forward-only (no gradient)
        sorted_ids: torch.Tensor,  # (M,) int32
        tile_bins: torch.Tensor,  # (num_tiles, 2) int32
        tiles_x: int,
        img_width: int,
        img_height: int,
        tile_size: int,
        background: torch.Tensor,  # (3,) float32
        abs_grad_accum: torch.Tensor
        | None,  # (N,), mutated in place by backward -- see below
    ):
        device = means2d.device
        n = means2d.shape[0]
        tiles_y = (tile_bins.shape[0] + tiles_x - 1) // tiles_x if tiles_x > 0 else 0

        means2d_c = means2d.contiguous()
        conics_c = conics.contiguous()
        opacities_c = opacities.contiguous()
        colors_c = colors.contiguous()
        depths_c = depths.detach().contiguous()
        sorted_ids_i32 = sorted_ids.to(torch.int32).contiguous()
        if sorted_ids_i32.numel() == 0:
            sorted_ids_i32 = torch.zeros(1, dtype=torch.int32, device=device)
        tile_bins_i32 = tile_bins.to(torch.int32).contiguous()

        out_image = torch.zeros(
            img_height, img_width, 3, device=device, dtype=torch.float32
        )
        out_depth = torch.zeros(
            img_height, img_width, device=device, dtype=torch.float32
        )
        out_final_T = torch.ones(
            img_height, img_width, device=device, dtype=torch.float32
        )
        out_last_contributor = torch.full(
            (img_height, img_width), -1, device=device, dtype=torch.int32
        )

        width_padded = tiles_x * tile_size
        height_padded = tiles_y * tile_size

        if n > 0 and width_padded > 0 and height_padded > 0:
            load_tile_kernel("rasterize", "rasterize_forward", tile_size)(
                means2d_c,
                conics_c,
                opacities_c,
                colors_c,
                depths_c,
                sorted_ids_i32,
                tile_bins_i32,
                int(tiles_x),
                int(img_width),
                int(img_height),
                int(tile_size),
                background,
                out_image,
                out_depth,
                out_final_T,
                out_last_contributor,
                threads=(width_padded, height_padded),
                group_size=(tile_size, tile_size),
            )

        ctx.save_for_backward(
            means2d_c,
            conics_c,
            opacities_c,
            colors_c,
            sorted_ids_i32,
            tile_bins_i32,
            out_final_T,
            out_last_contributor,
            background,
        )
        ctx.tiles_x = tiles_x
        ctx.tiles_y = tiles_y
        ctx.img_width = img_width
        ctx.img_height = img_height
        ctx.tile_size = tile_size
        ctx.n = n
        ctx.abs_grad_accum = abs_grad_accum
        # Forward-only outputs (see backward): marked so that they come out
        # with requires_grad=False instead of looking differentiable while
        # backward silently drops their gradient.
        ctx.mark_non_differentiable(out_depth, out_final_T)
        return out_image, out_depth, out_final_T

    @staticmethod
    def backward(ctx, grad_out_image, grad_out_depth, grad_final_T):
        # grad_out_depth / grad_final_T are always zero: both outputs are
        # marked non-differentiable in forward (depth for visualisation and
        # seeding, final_T for coverage detection). Depth supervision would
        # need a real backward through out_depth.
        (
            means2d,
            conics,
            opacities,
            colors,
            sorted_ids,
            tile_bins,
            final_T,
            last_contributor,
            background,
        ) = ctx.saved_tensors
        device = means2d.device
        n = ctx.n

        d_means2d = torch.zeros(n, 2, device=device, dtype=torch.float32)
        d_conics = torch.zeros(n, 3, device=device, dtype=torch.float32)
        d_opacities = torch.zeros(n, device=device, dtype=torch.float32)
        d_colors = torch.zeros(n, 3, device=device, dtype=torch.float32)
        # AbsGS-style densification signal (see kernels/rasterize.metal):
        # if the caller passed a persistent accumulator, the kernel adds
        # into it in place -- since it's the same tensor object the caller
        # holds a reference to, no need to return it through the normal
        # autograd gradient machinery (which only allows one gradient per
        # forward() input, matching that input's shape/semantics).
        abs_grad_accum = ctx.abs_grad_accum
        if abs_grad_accum is None:
            abs_grad_accum = torch.zeros(n, device=device, dtype=torch.float32)

        width_padded = ctx.tiles_x * ctx.tile_size
        height_padded = ctx.tiles_y * ctx.tile_size

        if n > 0 and width_padded > 0 and height_padded > 0:
            load_tile_kernel("rasterize", "rasterize_backward", ctx.tile_size)(
                means2d,
                conics,
                opacities,
                colors,
                sorted_ids,
                tile_bins,
                int(ctx.tiles_x),
                int(ctx.img_width),
                int(ctx.img_height),
                int(ctx.tile_size),
                background,
                final_T,
                last_contributor,
                grad_out_image.contiguous(),
                d_means2d,
                d_conics,
                d_opacities,
                d_colors,
                abs_grad_accum,
                threads=(width_padded, height_padded),
                group_size=(ctx.tile_size, ctx.tile_size),
            )

        # One gradient per forward() input: means2d, conics, opacities,
        # colors get real gradients; depths, sorted_ids, tile_bins, tiles_x,
        # img_width, img_height, tile_size, background, abs_grad_accum don't.
        return (
            d_means2d,
            d_conics,
            d_opacities,
            d_colors,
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


def rasterize_gaussians(
    means2d: torch.Tensor,
    depths: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    radii: torch.Tensor,
    valid: torch.Tensor,
    img_width: int,
    img_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    background: torch.Tensor | None = None,
    return_aux: bool = False,
    abs_grad_accum: torch.Tensor | None = None,
):
    """Tile-based differentiable alpha-compositing rasterization.

    `means2d`, `conics`, `opacities`, `colors` are the differentiable
    per-gaussian tensors (e.g. from `project_gaussians`); `depths`, `radii`,
    `valid` are used only for (non-differentiable) tile binning.

    If `return_aux` is True, returns `(image, depth, final_T)`. `depth` is
    the alpha-weighted expected depth per pixel (forward-only, no
    gradient); `final_T` is the per-pixel final transmittance -- close to 1
    means (almost) no gaussian contributed to that pixel, used by
    metalsplat.seed to find uncovered regions. Divide depth by
    (1 - final_T) to normalise it where coverage is partial.

    If `abs_grad_accum` ((N,) tensor) is given, `backward()` atomically
    adds each pixel's |contribution| to each gaussian's screen-space
    position into it (AbsGS-style densification signal -- see
    kernels/rasterize.metal -- which doesn't cancel out the way
    means2d.grad's signed sum can). Pass the same persistent tensor across
    many steps to accumulate; it's mutated in place, not returned.
    """
    device = means2d.device
    n = means2d.shape[0]
    require_mps("means2d", device)
    check_float32("means2d", means2d, (n, 2), device)
    check_float32("depths", depths, (n,), device)
    check_float32("conics", conics, (n, 3), device)
    check_float32("opacities", opacities, (n,), device)
    check_float32("colors", colors, (n, 3), device)
    check_shape("radii", radii, (n,))
    check_shape("valid", valid, (n,))
    check_accumulator("abs_grad_accum", abs_grad_accum, n, device)
    background = kernel_background(background, device)

    binning = bin_and_sort_gaussians(
        means2d.detach(),
        depths.detach(),
        conics.detach(),
        radii.detach(),
        valid,
        img_width,
        img_height,
        tile_size,
        # Opacity-aware bounding boxes: the box ends exactly where alpha
        # drops below the rasterizer's 1/255 cutoff, so no gaussian is cut
        # off at a tile border (see tiling_ref.sigma_extent).
        opacities=opacities.detach(),
    )

    image, depth, final_T = _RasterizeGaussiansImpl.apply(
        means2d,
        conics,
        opacities,
        colors,
        depths,
        binning.sorted_gaussian_ids,
        binning.tile_bins,
        binning.tiles_x,
        img_width,
        img_height,
        tile_size,
        background,
        abs_grad_accum,
    )
    if return_aux:
        return image, depth, final_T
    return image


@torch.no_grad()
def count_contributions(
    means2d: torch.Tensor,
    depths: torch.Tensor,
    conics: torch.Tensor,
    opacities: torch.Tensor,
    radii: torch.Tensor,
    valid: torch.Tensor,
    mask: torch.Tensor,
    img_width: int,
    img_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> torch.Tensor:
    """For each gaussian, how many pixels with `mask` set it composites into
    -- the pixels `rasterize_gaussians` would blend it into with these same
    inputs (alpha >= 1/255, before the pixel saturates). Returns (N,) int32.
    `mask` is (H, W); any nonzero value counts.
    """
    device = means2d.device
    n = means2d.shape[0]
    require_mps("means2d", device)
    check_shape("mask", mask, (img_height, img_width))
    counts = torch.zeros(n, dtype=torch.int32, device=device)
    if n == 0:
        return counts
    binning = bin_and_sort_gaussians(
        means2d, depths, conics, radii, valid, img_width, img_height, tile_size,
        opacities=opacities,
    )  # fmt: skip
    if binning.sorted_gaussian_ids.numel() == 0:
        return counts
    load_kernel("rasterize").rasterize_count_contributions(
        means2d.contiguous().float(),
        conics.contiguous().float(),
        opacities.contiguous().float(),
        binning.sorted_gaussian_ids.to(torch.int32).contiguous(),
        binning.tile_bins.to(torch.int32).contiguous(),
        mask.contiguous().float(),
        binning.tiles_x,
        img_width,
        img_height,
        tile_size,
        counts,
        threads=(binning.tiles_x * tile_size, binning.tiles_y * tile_size),
        group_size=(tile_size, tile_size),
    )
    return counts
