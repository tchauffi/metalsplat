#include <metal_stdlib>
using namespace metal;

// Tile binning: turn per-gaussian screen rectangles into (gaussian, tile)
// pairs.
//
// Each gaussian arrives as an axis-aligned pixel-space rectangle
// (xmin, ymin, xmax, ymax) covering everywhere it can composite. How that
// rectangle is found is the projection's business, not binning's: 3DGS
// bounds its conic ellipse (ellipse_rects below), 2DGS bounds the exact
// perspective image of its disk (kernels/project_2dgs.metal). An empty
// rectangle (xmax < xmin, or NaN) touches no tile.
//
// Split into two passes over the same rectangles because the output length
// is data-dependent -- pass 1 counts the tiles each gaussian touches, the
// host prefix-sums those counts to get each gaussian's write offset and the
// total buffer size, and pass 2 writes the pairs.
//
// Pass 2 emits a sort key rather than a tile id: (tile_id << 32) | depth_bits,
// so one ordinary sort of the keys orders pairs by tile and, within a tile,
// front-to-back by depth. The raw float32 bit pattern of a positive float
// already compares correctly as an integer, and every gaussian that gets here
// has depth > near > 0.

// Per-axis half-extents of the projected gaussian, `k` sigmas out, from the
// conic. `k` comes from the host per gaussian: 3 by default, or the
// opacity-aware distance at which the rasterizer's alpha falls below 1/255
// (see reference/tiling_ref.py sigma_extent).
// The conic is the inverse of the 2D covariance, so inverting it back gives
// Sigma2d, whose diagonal is what bounds the ellipse along x and y.
//
// Bounding the ellipse by a circle of radius 3*sqrt(lambda_max) -- which is
// what this used to do, and what the reference 3DGS implementation does --
// is very loose for an elongated gaussian: a thin diagonal splat gets a box
// as wide as it is long. On the garden scene the tight box produces 43%
// fewer (gaussian, tile) pairs, which is less to sort and less for the
// rasterizer to walk per tile.
inline float2 ellipse_half_extents(float3 conic, float k)
{
    float det = conic.x * conic.z - conic.y * conic.y;
    if (det <= 0.0) return float2(0.0);
    // Sigma2d = inv(conic): diagonal entries are conic.z/det and conic.x/det.
    return float2(k * sqrt(max(conic.z / det, 0.0)),
                  k * sqrt(max(conic.x / det, 0.0)));
}

// 3DGS: the rectangle bounding each gaussian's ellipse `extent` sigmas out,
// or an empty one for a culled gaussian (invalid, zero radius, or too faint
// to reach the alpha cutoff anywhere).
kernel void ellipse_rects(
    device const float* means2d,        // (N,2)
    device const float* conics,          // (N,3) a,b,c
    device const float* radii,            // (N,)
    device const float* valid,             // (N,)
    device const float* extent,             // (N,) half-extent in sigmas, 0 = cull
    device float* rects,                     // (N,4) out
    uint gid [[thread_position_in_grid]])
{
    float r = radii[gid];
    float ext = extent[gid];
    if (valid[gid] < 0.5 || r <= 0.0 || ext <= 0.0) {
        rects[gid * 4 + 0] = 0.0; rects[gid * 4 + 1] = 0.0;
        rects[gid * 4 + 2] = -1.0; rects[gid * 4 + 3] = -1.0;
        return;
    }
    float2 h = ellipse_half_extents(
        float3(conics[gid * 3 + 0], conics[gid * 3 + 1], conics[gid * 3 + 2]), ext);
    float mx = means2d[gid * 2 + 0], my = means2d[gid * 2 + 1];
    rects[gid * 4 + 0] = mx - h.x;
    rects[gid * 4 + 1] = my - h.y;
    rects[gid * 4 + 2] = mx + h.x;
    rects[gid * 4 + 3] = my + h.y;
}

inline void tile_bbox(float4 rect,
                      int tiles_x, int tiles_y, float tile_size,
                      thread int& min_tx, thread int& min_ty,
                      thread int& span_x, thread int& span_y)
{
    min_tx = 0; min_ty = 0; span_x = 0; span_y = 0;
    // Written as !(>=) so a NaN coordinate also reads as empty.
    if (!(rect.z >= rect.x) || !(rect.w >= rect.y)) return;

    // Clamp to just outside the tile grid before converting to int, so an
    // unbounded or huge rectangle cannot overflow the conversion. Clamping
    // to [-1, grid] preserves which tiles a rectangle touches: anything
    // entirely off one side stays entirely off it.
    float gx = float(tiles_x) * tile_size, gy = float(tiles_y) * tile_size;
    float x0 = clamp(rect.x, -1.0, gx), x1 = clamp(rect.z, -1.0, gx);
    float y0 = clamp(rect.y, -1.0, gy), y1 = clamp(rect.w, -1.0, gy);

    // Deliberately asymmetric clamping, matching reference/tiling_ref.py:
    // the low edge is clamped up to 0 and the high edge down to the last
    // tile, but neither is clamped at the other end. A rectangle entirely
    // off the left of the image therefore ends up with max < min, hence a
    // negative span, which the max(..., 0) below turns into "touches nothing"
    // -- that is what culls it.
    int lo_x = (int)floor(x0 / tile_size);
    int hi_x = (int)floor(x1 / tile_size);
    int lo_y = (int)floor(y0 / tile_size);
    int hi_y = (int)floor(y1 / tile_size);

    min_tx = max(lo_x, 0);
    min_ty = max(lo_y, 0);
    span_x = max(min(hi_x, tiles_x - 1) - min_tx + 1, 0);
    span_y = max(min(hi_y, tiles_y - 1) - min_ty + 1, 0);
}

inline float4 load_rect(device const float* rects, uint gid)
{
    return float4(rects[gid * 4 + 0], rects[gid * 4 + 1],
                  rects[gid * 4 + 2], rects[gid * 4 + 3]);
}

kernel void tile_counts(
    device const float* rects,          // (N,4) xmin, ymin, xmax, ymax
    device const float* valid,           // (N,)
    constant int& tiles_x,
    constant int& tiles_y,
    constant float& tile_size,
    device int* counts,                    // (N,) out
    uint gid [[thread_position_in_grid]])
{
    if (valid[gid] < 0.5) {
        counts[gid] = 0;
        return;
    }
    int min_tx, min_ty, span_x, span_y;
    tile_bbox(load_rect(rects, gid), tiles_x, tiles_y, tile_size,
              min_tx, min_ty, span_x, span_y);
    counts[gid] = span_x * span_y;
}

kernel void tile_pairs(
    device const float* rects,          // (N,4) xmin, ymin, xmax, ymax
    device const float* depths,          // (N,)
    device const float* valid,            // (N,)
    device const int* offsets,             // (N,) exclusive prefix sum of counts
    constant int& tiles_x,
    constant int& tiles_y,
    constant float& tile_size,
    device long* out_keys,                   // (M,) out
    device int* out_gaussian_ids,             // (M,) out
    uint gid [[thread_position_in_grid]])
{
    if (valid[gid] < 0.5) return;

    int min_tx, min_ty, span_x, span_y;
    tile_bbox(load_rect(rects, gid), tiles_x, tiles_y, tile_size,
              min_tx, min_ty, span_x, span_y);
    if (span_x <= 0 || span_y <= 0) return;

    // Reinterpret, not convert: the bit pattern is the sortable part of the key.
    long depth_bits = (long)as_type<uint>(depths[gid]);
    int base = offsets[gid];
    int k = 0;

    // Row-major over the gaussian's tile block (y outer, x inner), matching
    // the reference's local_i / row_span decomposition. Pairs from one
    // gaussian always land in distinct tiles, so they never tie on the key.
    for (int ty = 0; ty < span_y; ++ty) {
        int row_base = (min_ty + ty) * tiles_x + min_tx;
        for (int tx = 0; tx < span_x; ++tx) {
            out_keys[base + k] = ((long)(row_base + tx) << 32) | depth_bits;
            out_gaussian_ids[base + k] = (int)gid;
            ++k;
        }
    }
}

// 3DGS: exact ellipse/tile overlap, one row of tiles at a time.
//
// The rectangle of a thin diagonal splat is mostly corner tiles its ellipse
// never enters. For each tile row this finds the x-interval the ellipse
// {d : a dx^2 + 2b dx dy + c dy^2 <= t} spans over the row's pixel centres,
// and keeps only the tiles with a pixel centre column inside it. The
// rasterizer tests alpha at pixel centres, so a dropped tile holds no pixel
// it would have composited.
//
// At height dy the ellipse spans x = (-b dy -+ sqrt(a t - det dy^2)) / a.
// The right end is concave in dy and the left end convex, so each one's
// extreme over the row is at the ellipse's own extremal point, clamped into
// the row. Mirrored by reference/tiling_ref.py
// ellipse_overlaps_tile.
struct EllipseBin {
    float2 mean;
    float a, b, det, t;
    float y_max;      // the ellipse's half-height
    float dy_right;   // dy of its rightmost point; the leftmost is at -dy_right
    float pad;        // pixels, for rounding in the mean and the roots
    bool exact;       // false: use the whole rectangle
};

inline EllipseBin load_ellipse(device const float* means2d,
                               device const float* conics,
                               device const float* extent, uint gid)
{
    EllipseBin e;
    e.mean = float2(means2d[gid * 2 + 0], means2d[gid * 2 + 1]);
    e.a = conics[gid * 3 + 0];
    e.b = conics[gid * 3 + 1];
    float c = conics[gid * 3 + 2];
    e.det = e.a * c - e.b * e.b;
    // Nearly singular conics lose det to cancellation: keep their rectangle.
    e.exact = e.det > 1e-4 * e.a * c;
    // Slightly enlarged, so rounding can only ever add a tile.
    e.t = extent[gid] * extent[gid] * 1.005 + 1e-3;
    e.y_max = sqrt(max(e.a * e.t / e.det, 0.0));
    e.dy_right = -e.b * sqrt(max(e.t / (c * e.det), 0.0));
    e.pad = 0.01 + 1e-6 * (fabs(e.mean.x) + fabs(e.mean.y));
    return e;
}

// Tiles [first, first + count) of row `ty` the ellipse overlaps, within the
// rectangle's [min_tx, min_tx + span_x).
inline int row_span(thread const EllipseBin& e, int ty, int min_tx, int span_x,
                    float tile_size, thread int& first)
{
    first = min_tx;
    if (!e.exact) return span_x;
    float y0 = float(ty) * tile_size + 0.5 - e.mean.y;
    float y1 = y0 + tile_size - 1.0;
    y0 = max(y0 - e.pad, -e.y_max);
    y1 = min(y1 + e.pad, e.y_max);
    if (y0 > y1) return 0;
    float dr = clamp(e.dy_right, y0, y1), dl = clamp(-e.dy_right, y0, y1);
    float right = (-e.b * dr + sqrt(max(e.a * e.t - e.det * dr * dr, 0.0))) / e.a;
    float left = (-e.b * dl - sqrt(max(e.a * e.t - e.det * dl * dl, 0.0))) / e.a;
    // First tile whose last pixel centre reaches `left`, last tile whose
    // first pixel centre is within `right`. Clamped before the conversion.
    float lo = ceil((e.mean.x + left - e.pad + 0.5) / tile_size) - 1.0;
    float hi = floor((e.mean.x + right + e.pad - 0.5) / tile_size);
    int last_tx = min_tx + span_x - 1;
    first = int(clamp(lo, float(min_tx), float(last_tx + 1)));
    int last = int(clamp(hi, float(min_tx - 1), float(last_tx)));
    return max(last - first + 1, 0);
}

kernel void ellipse_tile_counts(
    device const float* rects,          // (N,4) from ellipse_rects; empty = culled
    device const float* means2d,         // (N,2)
    device const float* conics,           // (N,3) a,b,c
    device const float* extent,            // (N,) half-extent in sigmas
    constant int& tiles_x,
    constant int& tiles_y,
    constant float& tile_size,
    device int* counts,                      // (N,) out
    uint gid [[thread_position_in_grid]])
{
    int min_tx, min_ty, span_x, span_y;
    tile_bbox(load_rect(rects, gid), tiles_x, tiles_y, tile_size,
              min_tx, min_ty, span_x, span_y);
    int total = span_x * span_y;
    if (total > 0) {
        EllipseBin e = load_ellipse(means2d, conics, extent, gid);
        if (e.exact) {
            total = 0;
            int first;
            for (int ty = 0; ty < span_y; ++ty)
                total += row_span(e, min_ty + ty, min_tx, span_x, tile_size, first);
        }
    }
    counts[gid] = total;
}

kernel void ellipse_tile_pairs(
    device const float* rects,          // (N,4)
    device const float* means2d,         // (N,2)
    device const float* conics,           // (N,3) a,b,c
    device const float* extent,            // (N,)
    device const float* depths,             // (N,)
    device const int* offsets,               // (N,) exclusive prefix sum of counts
    constant int& tiles_x,
    constant int& tiles_y,
    constant float& tile_size,
    device long* out_keys,                     // (M,) out
    device int* out_gaussian_ids,               // (M,) out
    uint gid [[thread_position_in_grid]])
{
    int min_tx, min_ty, span_x, span_y;
    tile_bbox(load_rect(rects, gid), tiles_x, tiles_y, tile_size,
              min_tx, min_ty, span_x, span_y);
    if (span_x <= 0 || span_y <= 0) return;

    EllipseBin e = load_ellipse(means2d, conics, extent, gid);
    long depth_bits = (long)as_type<uint>(depths[gid]);
    int k = offsets[gid];
    for (int ty = min_ty; ty < min_ty + span_y; ++ty) {
        int first;
        int n = row_span(e, ty, min_tx, span_x, tile_size, first);
        for (int tx = first; tx < first + n; ++tx) {
            out_keys[k] = ((long)(ty * tiles_x + tx) << 32) | depth_bits;
            out_gaussian_ids[k] = (int)gid;
            ++k;
        }
    }
}

// After the sort: gathers the gaussian ids into sorted order and finds each
// tile's [start, end) range, one thread per pair. Where the tile id steps
// from `prev` to `t`, every tile in (prev, t] starts here and every tile in
// [prev, t) ends here, so empty tiles get an empty range at their position.
kernel void sorted_tile_ranges(
    device const long* keys,            // (M,) unsorted, from the pair kernels
    device const int* gaussian_ids,      // (M,) unsorted
    device const long* order,             // (M,) argsort of keys
    constant int& num_pairs,
    constant int& num_tiles,
    device int* sorted_gaussian_ids,        // (M,) out
    device int* tile_bins,                   // (num_tiles, 2) out
    uint gid [[thread_position_in_grid]])
{
    int i = int(gid);
    long src = order[i];
    sorted_gaussian_ids[i] = gaussian_ids[src];
    int t = int(keys[src] >> 32);
    int prev = i > 0 ? int(keys[order[i - 1]] >> 32) : -1;
    for (int k = prev + 1; k <= t; ++k) tile_bins[2 * k] = i;
    for (int k = max(prev, 0); k < t; ++k) tile_bins[2 * k + 1] = i;
    if (i == num_pairs - 1) {
        for (int k = t; k < num_tiles; ++k) tile_bins[2 * k + 1] = num_pairs;
        for (int k = t + 1; k < num_tiles; ++k) tile_bins[2 * k] = num_pairs;
    }
}
