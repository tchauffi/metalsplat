// Tile-based front-to-back alpha-compositing rasterizer, forward + backward.
// Mirrors metalsplat.reference.rasterize_ref.rasterize_gaussians (a brute
// force per-pixel-over-all-gaussians implementation) exactly in the math;
// that module is the oracle these kernels are tested against. Dispatch is
// one thread per pixel, one threadgroup per tile (threads=(tiles_x*T,
// tiles_y*T), group_size=(T,T)), matching gsplat's tiled layout.
#include <metal_stdlib>
#include <metal_atomic>
using namespace metal;

inline float gaussian_alpha(float2 d, float a, float b, float c, float opacity, thread float& power_out) {
    float power = -0.5 * (a * d.x * d.x + 2.0 * b * d.x * d.y + c * d.y * d.y);
    power_out = power;
    if (power > 0.0) return 0.0;
    return min(0.99, opacity * exp(power));
}

// Sub-tile culling, used by both passes. A tile's list holds every gaussian
// touching any of its pixels, but most touch only a few. So each SIMD group
// covers a compact 8x4 block of the tile, tests the batch against that block
// (each lane takes a share of the batch), and its pixels walk only the
// gaussians that can reach the block. The per-pixel alpha test is unchanged
// and the block test errs towards keeping, so the image is bit-identical.
// Lego, 245k gaussians, 800x800: forward + backward + loss 14.3 -> 12.5 ms.

// Pixel of a 16x16 tile for thread `idx`, numbered block by block: 32
// consecutive threads (a SIMD group) cover 8x4 pixels, not a 16x2 strip.
// Other tile sizes keep Metal's order; the culling is correct for any order.
inline uint2 tile_pixel(uint idx, uint2 local_pos, int tile_size) {
    if (tile_size != 16) return local_pos;
    return uint2((idx & 7u) + ((idx >> 5) & 1u) * 8u,
                 ((idx >> 3) & 3u) + ((idx >> 6) & 3u) * 4u);
}

// Minimum over dy in [lo, hi] of a dx^2 + 2b dx dy + c dy^2, less a margin for
// the cancellation between its terms.
inline float edge_q(float dx, float lo, float hi, float a, float b, float c) {
    float dy = clamp(-b * dx / c, lo, hi);
    float aa = a * dx * dx, cc = c * dy * dy;
    return aa + 2.0 * b * dx * dy + cc - 1e-5 * (aa + cc);
}

// False only if alpha < 1/255 everywhere in the rectangle [lo, hi]. With the
// mean outside it, the quadratic form is smallest on one of the four edges.
inline bool touches_block(float2 mean, float3 cn, float opacity, float2 lo, float2 hi) {
    float2 l = lo - mean, h = hi - mean;
    if (all(l <= 0.0) && all(h >= 0.0)) return true;
    float t = 2.0 * log(255.0 * opacity);  // alpha >= 1/255 iff q <= t
    t += 0.005 * fabs(t) + 1e-3;            // so rounding only ever keeps
    float q = min(min(edge_q(l.x, l.y, h.y, cn.x, cn.y, cn.z), edge_q(h.x, l.y, h.y, cn.x, cn.y, cn.z)),
                  min(edge_q(l.y, l.x, h.x, cn.z, cn.y, cn.x), edge_q(h.y, l.x, h.x, cn.z, cn.y, cn.x)));
    return !(q > t);
}

// Forward. The threadgroup walks its tile's list in batches: each batch is
// loaded once into threadgroup memory (every pixel of the tile reads every
// gaussian, so this replaces T*T device reads with one), and the walk stops
// as soon as every pixel of the tile has saturated, instead of each thread
// reaching that point alone. Each pixel still composites the same gaussians
// in the same order, so the output is unchanged.
#define FORWARD_BATCH 256

kernel void rasterize_forward(
    device const float* means2d,             // (N,2)
    device const float* conics,               // (N,3) a,b,c
    device const float* opacities,             // (N,)
    device const float* colors,                 // (N,3)
    device const float* depths,                  // (N,) camera-space z
    device const int* sorted_ids,                 // (M,)
    device const int* tile_bins,                   // (num_tiles,2)
    constant int& tiles_x,
    constant int& img_width,
    constant int& img_height,
    constant int& tile_size,
    constant float* background,
    device float* out_image,                         // (H,W,3)
    device float* out_depth,                           // (H,W) alpha-weighted expected depth
    device float* out_final_T,                          // (H,W)
    device int* out_last_contributor,                     // (H,W)
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]],
    uint local_idx [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_width [[threads_per_simdgroup]])
{
    threadgroup float2 sh_mean[FORWARD_BATCH];
    threadgroup float3 sh_conic[FORWARD_BATCH];
    threadgroup float sh_opacity[FORWARD_BATCH];
    threadgroup float3 sh_color[FORWARD_BATCH];
    threadgroup float sh_depth[FORWARD_BATCH];
    threadgroup atomic_uint n_done;

    uint2 lp = tile_pixel(local_idx, local_pos, tile_size);
    uint px = tg_pos.x * uint(tile_size) + lp.x;
    uint py = tg_pos.y * uint(tile_size) + lp.y;
    // Lanes present: a tile under 32 pixels fills only part of a SIMD group.
    uint width = min(simd_width, simd_max(lane) + 1);
    float2 block_lo = float2(simd_min(px), simd_min(py)) + 0.5;
    float2 block_hi = float2(simd_max(px), simd_max(py)) + 0.5;
    // No early return: every thread must reach the barriers below, so
    // out-of-bounds threads stay alive, already "done".
    bool inside = (px < uint(img_width)) && (py < uint(img_height));
    uint n_threads = uint(tile_size * tile_size);

    uint tile_id = tg_pos.y * uint(tiles_x) + tg_pos.x;
    int start = tile_bins[tile_id * 2 + 0];
    int end = tile_bins[tile_id * 2 + 1];

    float2 pixel_center = float2(float(px) + 0.5, float(py) + 0.5);
    float3 accum = float3(0.0, 0.0, 0.0);
    float accum_depth = 0.0;
    float T = 1.0;
    int last_contributor = -1;
    bool done = !inside;

    for (int batch_start = start; batch_start < end; batch_start += FORWARD_BATCH) {
        int count = min(FORWARD_BATCH, end - batch_start);
        // Thread 0 may reset the counter while a slower thread still reads
        // the previous batch's value: harmless, since the walk only stops
        // when every thread is done, and then nobody resets it.
        if (local_idx == 0) atomic_store_explicit(&n_done, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (done) atomic_fetch_add_explicit(&n_done, 1u, memory_order_relaxed);
        // Strided, as in the backward: fewer threads than slots below 16x16.
        for (int s = int(local_idx); s < count; s += int(n_threads)) {
            int gid = sorted_ids[batch_start + s];
            sh_mean[s] = float2(means2d[gid * 2 + 0], means2d[gid * 2 + 1]);
            sh_conic[s] = float3(conics[gid * 3 + 0], conics[gid * 3 + 1], conics[gid * 3 + 2]);
            sh_opacity[s] = opacities[gid];
            sh_color[s] = float3(colors[gid * 3 + 0], colors[gid * 3 + 1], colors[gid * 3 + 2]);
            sh_depth[s] = depths[gid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&n_done, memory_order_relaxed) == n_threads) break;

        // Bit s: gaussian s of the batch can reach this SIMD group's block.
        uint masks[FORWARD_BATCH / 32] = {0};
        for (int s = int(lane); s < count; s += int(width))
            if (touches_block(sh_mean[s], sh_conic[s], sh_opacity[s], block_lo, block_hi))
                masks[s / 32] |= 1u << (s % 32);
        for (int w = 0; w < FORWARD_BATCH / 32; w++) masks[w] = simd_or(masks[w]);

        for (int w = 0; w < FORWARD_BATCH / 32 && !done; w++)
        for (uint m = masks[w]; m != 0; m &= m - 1) {
            int j = w * 32 + int(ctz(m));
            float2 d = pixel_center - sh_mean[j];
            float3 cn = sh_conic[j];
            float power;
            float alpha = gaussian_alpha(d, cn.x, cn.y, cn.z, sh_opacity[j], power);
            if (alpha < (1.0 / 255.0)) continue;

            float test_T = T * (1.0 - alpha);
            if (test_T < 1e-4) {
                done = true;
                break;
            }

            float weight = T * alpha;
            accum += weight * sh_color[j];
            accum_depth += weight * sh_depth[j];
            T = test_T;
            last_contributor = batch_start + j;
        }
    }
    if (!inside) return;

    accum += T * float3(background[0], background[1], background[2]);

    uint pixel_idx = py * uint(img_width) + px;
    out_image[pixel_idx * 3 + 0] = accum.x;
    out_image[pixel_idx * 3 + 1] = accum.y;
    out_image[pixel_idx * 3 + 2] = accum.z;
    out_depth[pixel_idx] = accum_depth;
    out_final_T[pixel_idx] = T;
    out_last_contributor[pixel_idx] = last_contributor;
}

// Backward. Two things dominate cost here, and both are addressed by having
// the whole threadgroup walk the tile's gaussian list in lockstep rather
// than each pixel walking it alone:
//
//  1. Atomics. Every contributing (pixel, gaussian) pair used to issue 11
//     global atomic adds, and a 16x16 tile means 256 threads hammering the
//     same gaussian's gradient slots. Now each SIMD group reduces its 32
//     lanes with simd_sum, and the tile's groups merge theirs (below), so
//     each gaussian gets one set of atomics per tile.
//  2. Loads. All 256 threads used to read the same gaussian's mean, conic,
//     opacity and colour from device memory. They are now staged once into
//     threadgroup memory per batch.
//
// The cost of lockstep is that a thread whose pixel saturated early still
// loops over the rest of the tile doing nothing. Two things bound that:
// the walk starts at the tile's deepest last contributor rather than the
// end of its list (nothing behind it touched any pixel), and a SIMD group
// skips its reductions for a gaussian none of its lanes composited.
//
// The tile's SIMD groups then merge their sums in threadgroup memory, so a
// gaussian gets one set of atomics per tile rather than one per group. The
// partial sums take MERGED_GROUPS * 40 bytes per gaussian of a batch, hence
// the small batch: 48 was fastest (256 without merging, 32, 64 and 80 were
// slower), as less threadgroup memory lets more tiles run at once. Tiles
// with more groups than that (tile_size > 16) skip the merge.
#define BACKWARD_BATCH 48
#define MERGED_GROUPS 8
#define BWORDS ((BACKWARD_BATCH + 31) / 32)  // mask words per batch

struct SplatGrad {
    packed_float3 color;
    float opacity;
    packed_float3 conic;
    packed_float2 mean;
    float abs;  // sum of |per-pixel contribution|
};

inline void add_splat_grad(SplatGrad g, int gid,
                           device atomic_float* d_means2d,
                           device atomic_float* d_conics,
                           device atomic_float* d_opacities,
                           device atomic_float* d_colors,
                           device atomic_float* d_means2d_abs)
{
    bool nonzero = any(float3(g.color) != 0.0) || g.opacity != 0.0
                || any(float3(g.conic) != 0.0) || any(float2(g.mean) != 0.0)
                || g.abs != 0.0;
    if (!nonzero) return;
    for (int c = 0; c < 3; ++c) {
        atomic_fetch_add_explicit(&d_colors[gid * 3 + c], g.color[c], memory_order_relaxed);
        atomic_fetch_add_explicit(&d_conics[gid * 3 + c], g.conic[c], memory_order_relaxed);
    }
    for (int c = 0; c < 2; ++c)
        atomic_fetch_add_explicit(&d_means2d[gid * 2 + c], g.mean[c], memory_order_relaxed);
    atomic_fetch_add_explicit(&d_opacities[gid], g.opacity, memory_order_relaxed);
    atomic_fetch_add_explicit(&d_means2d_abs[gid], g.abs, memory_order_relaxed);
}

kernel void rasterize_backward(
    device const float* means2d,             // (N,2)
    device const float* conics,               // (N,3)
    device const float* opacities,             // (N,)
    device const float* colors,                 // (N,3)
    device const int* sorted_ids,                // (M,)
    device const int* tile_bins,                  // (num_tiles,2)
    constant int& tiles_x,
    constant int& img_width,
    constant int& img_height,
    constant int& tile_size,
    constant float* background,
    device const float* final_T,                     // (H,W), from forward
    device const int* last_contributor,                // (H,W), from forward
    device const float* d_out_image,                     // (H,W,3)
    device atomic_float* d_means2d,                        // (N,2)
    device atomic_float* d_conics,                          // (N,3)
    device atomic_float* d_opacities,                        // (N,)
    device atomic_float* d_colors,                            // (N,3)
    device atomic_float* d_means2d_abs,                        // (N,) sum of |per-pixel contribution|
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]],
    uint local_idx [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint num_groups [[simdgroups_per_threadgroup]],
    uint simd_width [[threads_per_simdgroup]])
{
    threadgroup atomic_int tile_last;
    threadgroup SplatGrad partial[MERGED_GROUPS][BACKWARD_BATCH];
    threadgroup uint touched[MERGED_GROUPS][BWORDS];
    threadgroup float2 sh_mean[BACKWARD_BATCH];
    threadgroup float3 sh_conic[BACKWARD_BATCH];
    threadgroup float sh_opacity[BACKWARD_BATCH];
    threadgroup float3 sh_color[BACKWARD_BATCH];
    threadgroup int sh_gid[BACKWARD_BATCH];

    uint2 lp = tile_pixel(local_idx, local_pos, tile_size);
    uint px = tg_pos.x * uint(tile_size) + lp.x;
    uint py = tg_pos.y * uint(tile_size) + lp.y;
    // Lanes present: a tile under 32 pixels fills only part of a SIMD group.
    uint width = min(simd_width, simd_max(lane) + 1);
    float2 block_lo = float2(simd_min(px), simd_min(py)) + 0.5;
    float2 block_hi = float2(simd_max(px), simd_max(py)) + 0.5;
    // No early return: simd_sum below requires every lane of the SIMD group
    // to reach it, so out-of-bounds threads stay alive and contribute zero.
    bool inside = (px < uint(img_width)) && (py < uint(img_height));

    uint tile_id = tg_pos.y * uint(tiles_x) + tg_pos.x;
    int start = tile_bins[tile_id * 2 + 0];
    int end = tile_bins[tile_id * 2 + 1];

    uint pixel_idx = inside ? (py * uint(img_width) + px) : 0;
    int last = inside ? last_contributor[pixel_idx] : -1;
    bool active = inside && (last >= 0);

    float2 pixel_center = float2(float(px) + 0.5, float(py) + 0.5);
    float3 d_C = active
        ? float3(d_out_image[pixel_idx * 3 + 0], d_out_image[pixel_idx * 3 + 1], d_out_image[pixel_idx * 3 + 2])
        : float3(0.0);
    float T = active ? final_T[pixel_idx] : 0.0;
    float3 A = float3(background[0], background[1], background[2]);  // suffix colour, starts at A_k = background

    bool merge = num_groups <= MERGED_GROUPS;

    // The deepest last contributor of any pixel in the tile: the list
    // behind it contributed to no pixel. -1 if none did (background tile).
    if (local_idx == 0) atomic_store_explicit(&tile_last, -1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int simd_last = simd_max(last);
    if (lane == 0) atomic_fetch_max_explicit(&tile_last, simd_last, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int walk_end = min(end, atomic_load_explicit(&tile_last, memory_order_relaxed) + 1);

    for (int batch_end = walk_end; batch_end > start; batch_end -= BACKWARD_BATCH) {
        int batch_start = max(start, batch_end - BACKWARD_BATCH);
        int count = batch_end - batch_start;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Strided: the threadgroup has tile_size^2 threads, which is fewer
        // than BACKWARD_BATCH for tile_size < 16, so one slot per thread
        // would leave the tail of the batch uninitialised.
        for (int s = int(local_idx); s < count; s += tile_size * tile_size) {
            int gid = sorted_ids[batch_start + s];
            sh_gid[s] = gid;
            sh_mean[s] = float2(means2d[gid * 2 + 0], means2d[gid * 2 + 1]);
            sh_conic[s] = float3(conics[gid * 3 + 0], conics[gid * 3 + 1], conics[gid * 3 + 2]);
            sh_opacity[s] = opacities[gid];
            sh_color[s] = float3(colors[gid * 3 + 0], colors[gid * 3 + 1], colors[gid * 3 + 2]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint masks[BWORDS] = {0};  // gaussians that can reach this group's block
        uint hit[BWORDS] = {0};    // those that at least one lane composited
        for (int s = int(lane); s < count; s += int(width))
            if (batch_start + s <= simd_last &&
                touches_block(sh_mean[s], sh_conic[s], sh_opacity[s], block_lo, block_hi))
                masks[s / 32] |= 1u << (s % 32);
        for (int w = 0; w < BWORDS; w++) masks[w] = simd_or(masks[w]);

        for (int w = BWORDS - 1; w >= 0; w--)
        for (uint m = masks[w]; m != 0;) {
            int bit = 31 - int(clz(m));
            m &= ~(1u << bit);
            int j = w * 32 + bit;
            float3 g_color = float3(0.0);
            float3 g_conic = float3(0.0);
            float2 g_mean = float2(0.0);
            float g_opacity = 0.0;
            float g_abs = 0.0;
            bool composited = false;

            // Gaussians past this pixel's last contributor never affected it.
            if (active && (batch_start + j) <= last) {
                float2 d = pixel_center - sh_mean[j];
                float3 cn = sh_conic[j];
                float opacity = sh_opacity[j];
                float power;
                float alpha = gaussian_alpha(d, cn.x, cn.y, cn.z, opacity, power);
                if (alpha >= (1.0 / 255.0)) {
                    composited = true;
                    T = T / (1.0 - alpha);  // recover T_i from T_{i+1}
                    float3 color = sh_color[j];

                    float3 dC_dalpha = T * (color - A);
                    float d_alpha_raw = dot(dC_dalpha, d_C);
                    float raw = opacity * exp(power);
                    // if alpha was clamped at 0.99, gradient doesn't flow through the clamp
                    if (raw >= 0.99) d_alpha_raw = 0.0;

                    g_color = (T * alpha) * d_C;
                    g_opacity = d_alpha_raw * exp(power);

                    float d_power = d_alpha_raw * raw;
                    g_conic = float3(d_power * (-0.5 * d.x * d.x),
                                     d_power * (-1.0 * d.x * d.y),
                                     d_power * (-0.5 * d.y * d.y));

                    float d_dx = d_power * (-(cn.x * d.x + cn.y * d.y));
                    float d_dy = d_power * (-(cn.y * d.x + cn.z * d.y));
                    g_mean = float2(-d_dx, -d_dy);

                    // AbsGS-style densification signal: sum of |per-pixel
                    // contribution| magnitudes rather than the (signed)
                    // gradient of the summed loss. Contributions from
                    // different pixels can have opposite signs and cancel out
                    // in d_means2d, hiding gaussians that are being pulled in
                    // conflicting directions by different parts of the image
                    // -- exactly the over-reconstructed/blurry case
                    // densification is supposed to catch.
                    g_abs = sqrt(d_dx * d_dx + d_dy * d_dy);

                    A = alpha * color + (1.0 - alpha) * A;
                }
            }

            // simd_any is uniform across the group, so the simd_sums below
            // it are still reached by every lane or by none.
            bool any_lane = simd_any(composited);
            if (!any_lane) continue;
            hit[w] |= 1u << bit;
            SplatGrad sum;
            sum.color = packed_float3(simd_sum(g_color));
            sum.opacity = simd_sum(g_opacity);
            sum.conic = packed_float3(simd_sum(g_conic));
            sum.mean = packed_float2(simd_sum(g_mean));
            sum.abs = simd_sum(g_abs);
            if (lane == 0) {
                if (merge) partial[group][j] = sum;
                else add_splat_grad(sum, sh_gid[j], d_means2d, d_conics,
                                    d_opacities, d_colors, d_means2d_abs);
            }
        }
        if (!merge) continue;
        if (lane == 0) for (int w = 0; w < BWORDS; w++) touched[group][w] = hit[w];

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = int(local_idx); j < count; j += tile_size * tile_size) {
            SplatGrad sum = {packed_float3(0.0), 0.0, packed_float3(0.0), packed_float2(0.0), 0.0};
            for (uint q = 0; q < num_groups; ++q) {
                if (!(touched[q][j / 32] & (1u << (j % 32)))) continue;
                sum.color += partial[q][j].color;
                sum.opacity += partial[q][j].opacity;
                sum.conic += partial[q][j].conic;
                sum.mean += partial[q][j].mean;
                sum.abs += partial[q][j].abs;
            }
            add_splat_grad(sum, sh_gid[j], d_means2d, d_conics, d_opacities,
                           d_colors, d_means2d_abs);
        }
    }
}

// Forward-only: for each pixel with mask[p] != 0, adds 1 to count[g] for
// every gaussian g the pixel composites -- the same alpha cutoff and the
// same saturation stop as rasterize_forward, so "composites" means exactly
// what it does there. FastGS's multi-view densification score is these
// counts over the high-error pixels of a few sampled views.
kernel void rasterize_count_contributions(
    device const float* means2d,             // (N,2)
    device const float* conics,               // (N,3)
    device const float* opacities,             // (N,)
    device const int* sorted_ids,               // (M,)
    device const int* tile_bins,                 // (num_tiles,2)
    device const float* mask,                     // (H,W), nonzero = count this pixel
    constant int& tiles_x,
    constant int& img_width,
    constant int& img_height,
    constant int& tile_size,
    device atomic_int* counts,                       // (N,), accumulated
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]])
{
    uint px = tg_pos.x * uint(tile_size) + local_pos.x;
    uint py = tg_pos.y * uint(tile_size) + local_pos.y;
    if (px >= uint(img_width) || py >= uint(img_height)) return;
    if (mask[py * uint(img_width) + px] == 0.0) return;

    uint tile_id = tg_pos.y * uint(tiles_x) + tg_pos.x;
    int start = tile_bins[tile_id * 2 + 0];
    int end = tile_bins[tile_id * 2 + 1];
    float2 pixel_center = float2(float(px) + 0.5, float(py) + 0.5);
    float T = 1.0;

    for (int idx = start; idx < end; idx++) {
        int gid = sorted_ids[idx];
        float2 d = pixel_center - float2(means2d[gid * 2 + 0], means2d[gid * 2 + 1]);
        float power;
        float alpha = gaussian_alpha(
            d, conics[gid * 3 + 0], conics[gid * 3 + 1], conics[gid * 3 + 2], opacities[gid], power);
        if (alpha < (1.0 / 255.0)) continue;
        float test_T = T * (1.0 - alpha);
        if (test_T < 1e-4) break;
        atomic_fetch_add_explicit(&counts[gid], 1, memory_order_relaxed);
        T = test_T;
    }
}
