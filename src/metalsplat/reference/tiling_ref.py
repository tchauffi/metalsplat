"""Pure-PyTorch tile binning and sorting: the executable spec and numerical
oracle for the Metal implementation in metalsplat.ops.tiling.

Kept as the reference rather than deleted -- it is what the kernel version
is tested against, and it runs on any device (including CPU), so it doubles
as a fallback backend.

Given each gaussian's screen rectangle, depth and validity, this builds:
- a flat list of (gaussian_id, tile_id) pairs, one per tile a gaussian
  touches, sorted by (tile_id, depth) so that within a tile the
  gaussians are front-to-back;
- per-tile [start, end) index ranges into that sorted list.

`bin_and_sort_rects` takes the rectangles directly; `bin_and_sort_gaussians`
derives them from a 3DGS conic first (`ellipse_rects`), then drops the
tiles its ellipse does not overlap (`ellipse_overlaps_tile`).

This whole stage is non-differentiable (radii/tile membership are discrete/
structural, matching gsplat), so it deliberately operates outside autograd.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

DEFAULT_TILE_SIZE = 16
# The rasterizer skips any gaussian whose alpha at a pixel is below this.
ALPHA_THRESHOLD = 1.0 / 255.0
# Bounding-box half-extent in sigmas when no opacity is given.
DEFAULT_SIGMA_EXTENT = 3.0
# The farthest any gaussian can reach before alpha falls below the cutoff:
# sigma_extent at opacity 1, sqrt(2 ln 255) ~= 3.33.
MAX_SIGMA_EXTENT = math.sqrt(2.0 * math.log(1.0 / ALPHA_THRESHOLD))


def sigma_extent(opacities: torch.Tensor | None, n: int, device) -> torch.Tensor:
    """(N,) half-extent of each gaussian's bounding box, in sigmas.

    Without opacities this is a fixed 3 sigma. With them it is the exact
    distance at which the rasterizer stops compositing the gaussian:
    alpha = opacity * exp(-d^2 / 2) falls below ALPHA_THRESHOLD at
    d = sqrt(2 ln(opacity / ALPHA_THRESHOLD)). A fixed 3 sigma is too short
    for anything more opaque than ~0.35 (up to 3.33 sigma at opacity 1), so
    a gaussian that still contributes stops dead at a tile border -- a
    visible hard edge -- and it is needlessly long for faint ones. A
    gaussian that never reaches the threshold gets 0 and is culled.
    """
    if opacities is None:
        return torch.full((n,), DEFAULT_SIGMA_EXTENT, device=device)
    ratio = opacities.float() / ALPHA_THRESHOLD
    return torch.where(ratio > 1.0, (2.0 * torch.log(ratio.clamp_min(1.0))).sqrt(), 0.0)


@dataclass
class TileBinningResult:
    tile_size: int
    tiles_x: int
    tiles_y: int
    sorted_gaussian_ids: torch.Tensor  # (M,) int32, M = total (gaussian, tile) pairs
    tile_bins: (
        torch.Tensor
    )  # (tiles_x * tiles_y, 2) int32, [start, end) into sorted_gaussian_ids


# The rectangle a culled gaussian gets: xmax < xmin, so it touches no tile.
EMPTY_RECT = (0.0, 0.0, -1.0, -1.0)


def ellipse_rects(
    means2d: torch.Tensor,  # (N, 2)
    conics: torch.Tensor,  # (N, 3) a, b, c -- inverse 2D covariance
    radii: torch.Tensor,  # (N,)
    valid: torch.Tensor,  # (N,) bool-ish
    extent: torch.Tensor,  # (N,) half-extent in sigmas, see sigma_extent
) -> torch.Tensor:
    """(N, 4) xmin, ymin, xmax, ymax bounding each gaussian's conic ellipse
    `extent` sigmas out; EMPTY_RECT for a culled one (invalid, zero radius,
    or too faint to reach the alpha cutoff anywhere).

    Per-axis half-extents from the conic (the inverse 2D covariance), not a
    circle of radius extent*sqrt(lambda_max). Bounding an elongated gaussian
    by its circumscribed circle gives a box as wide as the splat is long; on
    the garden scene the tight box produces 43% fewer (gaussian, tile)
    pairs.
    """
    valid_mask = valid > 0.5 if valid.dtype != torch.bool else valid
    culled = ~(valid_mask & (radii > 0) & (extent > 0))

    det = conics[:, 0] * conics[:, 2] - conics[:, 1] * conics[:, 1]
    det_safe = det.clamp_min(1e-12)
    half_w = extent * (conics[:, 2] / det_safe).clamp_min(0.0).sqrt()
    half_h = extent * (conics[:, 0] / det_safe).clamp_min(0.0).sqrt()
    degenerate = det <= 0
    half_w = torch.where(degenerate, torch.zeros_like(half_w), half_w)
    half_h = torch.where(degenerate, torch.zeros_like(half_h), half_h)

    rects = torch.stack(
        [
            means2d[:, 0] - half_w,
            means2d[:, 1] - half_h,
            means2d[:, 0] + half_w,
            means2d[:, 1] + half_h,
        ],
        dim=-1,
    )
    empty = torch.tensor(EMPTY_RECT, device=rects.device, dtype=rects.dtype)
    return torch.where(culled[:, None], empty, rects)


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
    opacities: torch.Tensor | None = None,  # (N,), see sigma_extent
) -> TileBinningResult:
    extent = sigma_extent(opacities, means2d.shape[0], means2d.device)
    rects = ellipse_rects(means2d, conics, radii, valid, extent)

    def overlaps(gaussian_id, tile_x, tile_y):
        return ellipse_overlaps_tile(
            means2d[gaussian_id], conics[gaussian_id], extent[gaussian_id],
            tile_x, tile_y, tile_size,
        )  # fmt: skip

    return bin_and_sort_rects(
        rects, depths, valid, img_width, img_height, tile_size, overlaps
    )


def ellipse_overlaps_tile(
    means2d: torch.Tensor,  # (M, 2)
    conics: torch.Tensor,  # (M, 3)
    extent: torch.Tensor,  # (M,) half-extent in sigmas
    tile_x: torch.Tensor,  # (M,)
    tile_y: torch.Tensor,  # (M,)
    tile_size: int,
) -> torch.Tensor:
    """(M,) bool: whether each ellipse, over the pixel-centre rows of its
    tile, spans any of the tile's pixel-centre columns.

    At height dy the ellipse a dx^2 + 2b dx dy + c dy^2 <= t spans
    x = (-b dy -+ sqrt(a t - det dy^2)) / a. The right end is concave in dy
    and the left end convex, so each one's extreme over the row is at the
    ellipse's own extremal point clamped into the row. `t` and the row are
    slightly enlarged, so rounding can only add a tile, and a nearly
    singular conic, whose det is lost to cancellation, overlaps every tile
    of its rectangle. See kernels/tiling.metal row_span.
    """
    a, b, c = conics.float().unbind(-1)
    mx, my = means2d.float().unbind(-1)
    det = a * c - b * b
    exact = det > 1e-4 * a * c
    det = torch.where(exact, det, 1.0)
    t = extent * extent * 1.005 + 1e-3
    y_max = (a * t / det).clamp_min(0.0).sqrt()
    dy_right = -b * (t / (c * det)).clamp_min(0.0).sqrt()
    pad = 0.01 + 1e-6 * (mx.abs() + my.abs())

    y0 = tile_y * float(tile_size) + 0.5 - my
    y1 = y0 + tile_size - 1.0
    y0 = torch.maximum(y0 - pad, -y_max)
    y1 = torch.minimum(y1 + pad, y_max)
    dr = torch.minimum(torch.maximum(dy_right, y0), y1)
    dl = torch.minimum(torch.maximum(-dy_right, y0), y1)
    right = (-b * dr + (a * t - det * dr * dr).clamp_min(0.0).sqrt()) / a
    left = (-b * dl - (a * t - det * dl * dl).clamp_min(0.0).sqrt()) / a
    first = ((mx + left - pad + 0.5) / tile_size).ceil() - 1.0
    last = ((mx + right + pad - 0.5) / tile_size).floor()
    return ~exact | ((y0 <= y1) & (tile_x >= first) & (tile_x <= last))


@torch.no_grad()
def bin_and_sort_rects(
    rects: torch.Tensor,  # (N, 4) xmin, ymin, xmax, ymax; empty if xmax < xmin
    depths: torch.Tensor,  # (N,)
    valid: torch.Tensor,  # (N,) bool-ish
    img_width: int,
    img_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlaps: Callable[..., torch.Tensor] | None = None,
) -> TileBinningResult:
    """Bins each valid gaussian into every tile its rectangle touches, or
    only those where `overlaps(gaussian_id, tile_x, tile_y)` is True."""
    device = rects.device
    n = rects.shape[0]
    tiles_x = (img_width + tile_size - 1) // tile_size
    tiles_y = (img_height + tile_size - 1) // tile_size
    num_tiles = tiles_x * tiles_y

    def _empty() -> TileBinningResult:
        return TileBinningResult(
            tile_size=tile_size,
            tiles_x=tiles_x,
            tiles_y=tiles_y,
            sorted_gaussian_ids=torch.empty(0, dtype=torch.int32, device=device),
            tile_bins=torch.zeros(num_tiles, 2, dtype=torch.int32, device=device),
        )

    valid_mask = valid > 0.5 if valid.dtype != torch.bool else valid
    # `>=` is False for NaN, so a NaN rectangle is empty too.
    non_empty = (rects[:, 2] >= rects[:, 0]) & (rects[:, 3] >= rects[:, 1])
    valid_mask = valid_mask & non_empty
    if n == 0 or not bool(valid_mask.any()):
        return _empty()

    idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)  # (K,)
    depths_v = depths[idx]

    # Clamp to just outside the tile grid before flooring (as the kernel
    # does), so an unbounded rectangle cannot overflow the integer
    # conversion; anything entirely off one side stays entirely off it.
    grid_w, grid_h = float(tiles_x * tile_size), float(tiles_y * tile_size)
    r = rects[idx]
    x0, x1 = r[:, 0].clamp(-1.0, grid_w), r[:, 2].clamp(-1.0, grid_w)
    y0, y1 = r[:, 1].clamp(-1.0, grid_h), r[:, 3].clamp(-1.0, grid_h)

    min_tx = torch.clamp((x0 / tile_size).floor().long(), min=0)
    max_tx = torch.clamp((x1 / tile_size).floor().long(), max=tiles_x - 1)
    min_ty = torch.clamp((y0 / tile_size).floor().long(), min=0)
    max_ty = torch.clamp((y1 / tile_size).floor().long(), max=tiles_y - 1)

    tiles_touched_x = (max_tx - min_tx + 1).clamp(min=0)
    tiles_touched_y = (max_ty - min_ty + 1).clamp(min=0)
    counts = tiles_touched_x * tiles_touched_y  # (K,)

    keep = counts > 0
    if not bool(keep.any()):
        return _empty()
    idx = idx[keep]
    depths_v = depths_v[keep]
    min_tx, min_ty = min_tx[keep], min_ty[keep]
    tiles_touched_x = tiles_touched_x[keep]
    counts = counts[keep]

    total_pairs = int(counts.sum().item())
    offsets = torch.cumsum(counts, dim=0) - counts  # exclusive prefix sum, (K,)

    # For each surviving gaussian k, emit `counts[k]` (gaussian, tile) pairs
    # by expanding its local tile-grid row-major. `local_i` is the pair's
    # position within its own gaussian's block of `counts[k]` entries.
    pair_gaussian_slot = torch.repeat_interleave(
        torch.arange(idx.shape[0], device=device), counts
    )  # (total_pairs,), indexes into the *kept* (idx/depths_v/...) arrays
    local_i = torch.arange(total_pairs, device=device) - offsets[pair_gaussian_slot]

    row_span = tiles_touched_x[pair_gaussian_slot]
    local_row = local_i // row_span
    local_col = local_i % row_span

    tile_x = min_tx[pair_gaussian_slot] + local_col
    tile_y = min_ty[pair_gaussian_slot] + local_row
    tile_id = tile_y * tiles_x + tile_x

    gaussian_id = idx[pair_gaussian_slot]
    depth = depths_v[pair_gaussian_slot]
    if overlaps is not None:
        hit = overlaps(gaussian_id, tile_x, tile_y)
        tile_id, gaussian_id, depth = tile_id[hit], gaussian_id[hit], depth[hit]

    # Single sortable key: (tile_id << 32) | depth_bits. Safe because valid
    # gaussians always have depth > near > 0, so the raw float32 bit pattern
    # already orders correctly as an unsigned integer.
    depth_bits = depth.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = (tile_id.to(torch.int64) << 32) | depth_bits

    # stable so that gaussians tying on (tile, depth) keep ascending-id
    # order, which is what the Metal implementation emits by construction.
    order = torch.argsort(key, stable=True)
    sorted_gaussian_ids = gaussian_id[order].to(torch.int32).contiguous()
    sorted_tile_ids = tile_id[order]

    boundaries = torch.arange(num_tiles + 1, device=device)
    tile_starts_ends = torch.searchsorted(sorted_tile_ids, boundaries)
    tile_bins = torch.stack([tile_starts_ends[:-1], tile_starts_ends[1:]], dim=-1).to(
        torch.int32
    )

    return TileBinningResult(
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        sorted_gaussian_ids=sorted_gaussian_ids,
        tile_bins=tile_bins,
    )
