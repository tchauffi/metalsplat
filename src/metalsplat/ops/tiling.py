"""Tile binning and sorting for the rasterizer, using Metal kernels for the
per-pair work and torch's sort for the ordering.

Given each gaussian's screen rectangle, depth and validity, this builds:
- a flat list of (gaussian_id, tile_id) pairs, one per tile a gaussian
  touches, sorted by (tile_id, depth) so that within a tile the
  gaussians are front-to-back;
- per-tile [start, end) index ranges into that sorted list.

`bin_and_sort_rects` takes the rectangles directly (2DGS computes exact
ones in its projection); `bin_and_sort_gaussians` starts from 3DGS's conic
and keeps only the tiles its ellipse overlaps, not its whole rectangle.

This whole stage is non-differentiable (radii/tile membership are discrete/
structural, matching gsplat), so it deliberately operates outside autograd.

The pure-PyTorch version this replaces lives in
metalsplat.reference.tiling_ref and remains the oracle it is tested
against. On the garden scene (438k gaussians, 1.97M pairs, 1297x840) that
version cost 16.3ms, of which the sort was only 4.6ms; the remaining 11.7ms
was expansion and gather traffic -- `repeat_interleave` to assign each pair
to a gaussian, integer div/mod to turn a flat index into a tile coordinate,
mask compaction, and several gathers over million-element arrays. The
kernels collapse all of that into one pass per gaussian before the sort and
one per pair after it, leaving the sort as the dominant remaining cost.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from metalsplat.kernels import _loader
from metalsplat.reference.tiling_ref import (
    DEFAULT_TILE_SIZE,
    TileBinningResult,
    sigma_extent,
)

__all__ = [
    "DEFAULT_TILE_SIZE",
    "TileBinningResult",
    "bin_and_sort_gaussians",
    "bin_and_sort_rects",
]


def _empty(tile_size: int, tiles_x: int, tiles_y: int, device) -> TileBinningResult:
    return TileBinningResult(
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        sorted_gaussian_ids=torch.empty(0, dtype=torch.int32, device=device),
        tile_bins=torch.zeros(tiles_x * tiles_y, 2, dtype=torch.int32, device=device),
    )


@torch.no_grad()
def bin_and_sort_gaussians(
    means2d: torch.Tensor,  # (N, 2)
    depths: torch.Tensor,  # (N,)
    conics: torch.Tensor,  # (N, 3) a, b, c -- inverse 2D covariance
    radii: torch.Tensor,  # (N,)
    valid: torch.Tensor,  # (N,) bool-ish
    img_width: int,
    img_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    opacities: torch.Tensor | None = None,  # (N,); see tiling_ref.sigma_extent
) -> TileBinningResult:
    """3DGS binning: each gaussian goes into the tiles with a pixel centre
    column its conic ellipse overlaps, out to the opacity-aware extent (see
    tiling_ref.sigma_extent)."""
    device = means2d.device
    n = means2d.shape[0]

    if device.type != "mps":  # CPU/other: fall back to the reference
        from metalsplat.reference.tiling_ref import bin_and_sort_gaussians as ref

        return ref(
            means2d,
            depths,
            conics,
            radii,
            valid,
            img_width,
            img_height,
            tile_size,
            opacities,
        )

    tiles_x = (img_width + tile_size - 1) // tile_size
    tiles_y = (img_height + tile_size - 1) // tile_size
    if n == 0:
        return _empty(tile_size, tiles_x, tiles_y, device)

    lib = _loader.load("tiling")
    means2d_c = means2d.contiguous().float()
    conics_c = conics.contiguous().float()
    depths_c = depths.contiguous().float()
    extent = sigma_extent(opacities, n, device).contiguous()
    rects = torch.empty(n, 4, dtype=torch.float32, device=device)
    lib.ellipse_rects(
        means2d_c,
        conics_c,
        radii.contiguous().float(),
        _as_float_flags(valid),
        extent,
        rects,
        threads=n,
    )
    ellipse = (rects, means2d_c, conics_c, extent)
    grid = (tiles_x, tiles_y, float(tile_size))

    counts = torch.empty(n, dtype=torch.int32, device=device)
    lib.ellipse_tile_counts(*ellipse, *grid, counts, threads=n)

    def emit(offsets, keys, gaussian_ids):
        lib.ellipse_tile_pairs(
            *ellipse, depths_c, offsets, *grid, keys, gaussian_ids, threads=n
        )

    return _emit_and_sort(counts, emit, tile_size, tiles_x, tiles_y)


@torch.no_grad()
def bin_and_sort_rects(
    rects: torch.Tensor,  # (N, 4) xmin, ymin, xmax, ymax in pixels; empty if xmax < xmin
    depths: torch.Tensor,  # (N,)
    valid: torch.Tensor,  # (N,) bool-ish
    img_width: int,
    img_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> TileBinningResult:
    """Bins each valid gaussian into every tile its rectangle touches."""
    device = rects.device
    n = rects.shape[0]
    tiles_x = (img_width + tile_size - 1) // tile_size
    tiles_y = (img_height + tile_size - 1) // tile_size

    if device.type != "mps":  # CPU/other: fall back to the reference
        from metalsplat.reference.tiling_ref import bin_and_sort_rects as ref

        return ref(rects, depths, valid, img_width, img_height, tile_size)

    if n == 0:
        return _empty(tile_size, tiles_x, tiles_y, device)

    rects_c = rects.contiguous().float()
    depths_c = depths.contiguous().float()
    valid_c = _as_float_flags(valid)

    lib = _loader.load("tiling")

    counts = torch.empty(n, dtype=torch.int32, device=device)
    lib.tile_counts(
        rects_c,
        valid_c,
        tiles_x,
        tiles_y,
        float(tile_size),
        counts,
        threads=n,
    )

    def emit(offsets, keys, gaussian_ids):
        lib.tile_pairs(
            rects_c,
            depths_c,
            valid_c,
            offsets,
            tiles_x,
            tiles_y,
            float(tile_size),
            keys,
            gaussian_ids,
            threads=n,
        )

    return _emit_and_sort(counts, emit, tile_size, tiles_x, tiles_y)


def _emit_and_sort(
    counts: torch.Tensor,  # (N,) int32, pairs per gaussian
    emit: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
) -> TileBinningResult:
    """Allocates the pair buffers from `counts`, has `emit(offsets, keys,
    gaussian_ids)` fill them, and sorts them into per-tile ranges."""
    device = counts.device
    # Exclusive prefix sum gives each gaussian the slot its pairs start at.
    # The .item() is a device sync, for the pair buffer's data-dependent
    # length. A buffer with spare capacity would avoid it, but sorting 25%
    # padding costs as much as the sync does (measured on lego and garden).
    inclusive = torch.cumsum(counts, dim=0, dtype=torch.int32)
    total_pairs = int(inclusive[-1].item())
    if total_pairs == 0:
        return _empty(tile_size, tiles_x, tiles_y, device)
    offsets = inclusive - counts

    keys = torch.empty(total_pairs, dtype=torch.int64, device=device)
    gaussian_ids = torch.empty(total_pairs, dtype=torch.int32, device=device)
    emit(offsets, keys, gaussian_ids)

    # Stable so that pairs tying on both tile and depth stay in ascending
    # gaussian order -- which is the order the kernel emits them in, and what
    # the reference produces too, so the two agree exactly rather than
    # only up to a permutation of ties.
    order = torch.argsort(keys, stable=True)
    sorted_gaussian_ids = torch.empty_like(gaussian_ids)
    tile_bins = torch.empty(tiles_x * tiles_y, 2, dtype=torch.int32, device=device)
    _loader.load("tiling").sorted_tile_ranges(
        keys,
        gaussian_ids,
        order,
        total_pairs,
        tiles_x * tiles_y,
        sorted_gaussian_ids,
        tile_bins,
        threads=total_pairs,
    )

    return TileBinningResult(
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        sorted_gaussian_ids=sorted_gaussian_ids,
        tile_bins=tile_bins,
    )


def _as_float_flags(valid: torch.Tensor) -> torch.Tensor:
    """`valid` as the contiguous 0.0/1.0 float32 buffer the kernels read."""
    if valid.dtype == torch.bool:
        return valid.to(torch.float32).contiguous()
    return valid.contiguous().float()
