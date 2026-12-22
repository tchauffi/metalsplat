// Fused SSIM, forward + backward with respect to `pred`. Mirrors the
// PyTorch reference metalsplat.losses._ssim_torch exactly (same window,
// same zero padding, variances as E[x^2] - mu^2) and is tested against it.
//
// Images are (H, W, C) float32, the layout the rasterizer produces, so no
// permute/copy is needed. The Gaussian window is separable, so every blur
// is a horizontal 1D pass followed by a vertical one -- 2 * (2r+1) taps per
// pixel instead of (2r+1)^2, and five moments in one sweep instead of five
// conv2d calls.
//
// With m1 = G*x, m2 = G*x^2, m12 = G*(x*y) (and the same for y), the map is
//   S = (2 mx my + C1)(2 sxy + C2) / ((mx^2 + my^2 + C1)(sxx + syy + C2))
// and dL/dx = G*(dS/dm1) + 2x G*(dS/dm2) + y G*(dS/dm12) -- the window is
// symmetric, so the adjoint of the blur is the same blur, and zero padding
// makes its adjoint a sum over in-image pixels only, which the same blur
// with the same bounds check computes.
#include <metal_stdlib>
using namespace metal;

constant float SSIM_C1 = 0.0001;  // 0.01^2
constant float SSIM_C2 = 0.0009;  // 0.03^2

// Pass 1: horizontal blur of the five moments.
// moments: (5, H, W, C) -- x, y, x*x, y*y, x*y.
kernel void ssim_forward_h(
    device const float* x,        // (H, W, C)
    device const float* y,        // (H, W, C)
    device const float* window,   // (2r+1,)
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    device float* moments,        // (5, H, W, C)
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid) / W, w = int(gid) % W;
    if (h >= H) return;
    int plane = H * W * C;
    for (int c = 0; c < C; c++) {
        float s_x = 0, s_y = 0, s_xx = 0, s_yy = 0, s_xy = 0;
        for (int k = -radius; k <= radius; k++) {
            int ww = w + k;
            if (ww < 0 || ww >= W) continue;
            float g = window[k + radius];
            int idx = (h * W + ww) * C + c;
            float xv = x[idx], yv = y[idx];
            s_x += g * xv;
            s_y += g * yv;
            s_xx += g * xv * xv;
            s_yy += g * yv * yv;
            s_xy += g * xv * yv;
        }
        int o = (h * W + w) * C + c;
        moments[0 * plane + o] = s_x;
        moments[1 * plane + o] = s_y;
        moments[2 * plane + o] = s_xx;
        moments[3 * plane + o] = s_yy;
        moments[4 * plane + o] = s_xy;
    }
}

// Pass 2: vertical blur, the SSIM map, and (if want_grad) the partials
// dS/dm1, dS/dm2, dS/dm12 for the backward pass.
kernel void ssim_forward_v(
    device const float* moments,  // (5, H, W, C), horizontally blurred
    device const float* window,
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    constant bool& want_grad,
    device float* ssim_map,       // (H, W, C)
    device float* partials,       // (3, H, W, C); untouched unless want_grad
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid) / W, w = int(gid) % W;
    if (h >= H) return;
    int plane = H * W * C;
    for (int c = 0; c < C; c++) {
        float mx = 0, my = 0, exx = 0, eyy = 0, exy = 0;
        for (int k = -radius; k <= radius; k++) {
            int hh = h + k;
            if (hh < 0 || hh >= H) continue;
            float g = window[k + radius];
            int idx = (hh * W + w) * C + c;
            mx += g * moments[0 * plane + idx];
            my += g * moments[1 * plane + idx];
            exx += g * moments[2 * plane + idx];
            eyy += g * moments[3 * plane + idx];
            exy += g * moments[4 * plane + idx];
        }
        float mx2 = mx * mx, my2 = my * my, mxy = mx * my;
        float sxx = exx - mx2, syy = eyy - my2, sxy = exy - mxy;
        float A = 2.0 * mxy + SSIM_C1;
        float B = 2.0 * sxy + SSIM_C2;
        float Cd = mx2 + my2 + SSIM_C1;
        float D = sxx + syy + SSIM_C2;
        float S = (A * B) / (Cd * D);
        int o = (h * W + w) * C + c;
        ssim_map[o] = S;
        if (want_grad) {
            float inv_cd = 1.0 / (Cd * D);
            // d/dmx through A, B (sxy = exy - mx my), Cd and D (sxx = exx - mx^2).
            float d_m1 = 2.0 * my * (B - A) * inv_cd - 2.0 * mx * S / Cd + 2.0 * mx * S / D;
            float d_m2 = -S / D;
            float d_m12 = 2.0 * A * inv_cd;
            partials[0 * plane + o] = d_m1;
            partials[1 * plane + o] = d_m2;
            partials[2 * plane + o] = d_m12;
        }
    }
}

// Backward pass 1: horizontal blur of the three partial maps.
kernel void ssim_backward_h(
    device const float* partials,  // (3, H, W, C)
    device const float* window,
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    device float* blurred,         // (3, H, W, C)
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid) / W, w = int(gid) % W;
    if (h >= H) return;
    int plane = H * W * C;
    for (int c = 0; c < C; c++) {
        float a = 0, b = 0, d = 0;
        for (int k = -radius; k <= radius; k++) {
            int ww = w + k;
            if (ww < 0 || ww >= W) continue;
            float g = window[k + radius];
            int idx = (h * W + ww) * C + c;
            a += g * partials[0 * plane + idx];
            b += g * partials[1 * plane + idx];
            d += g * partials[2 * plane + idx];
        }
        int o = (h * W + w) * C + c;
        blurred[0 * plane + o] = a;
        blurred[1 * plane + o] = b;
        blurred[2 * plane + o] = d;
    }
}

// Backward pass 2: vertical blur, then the chain rule into x.
// `scale` is the upstream gradient of the mean, grad_out / (H*W*C).
kernel void ssim_backward_v(
    device const float* blurred,   // (3, H, W, C), horizontally blurred partials
    device const float* x,
    device const float* y,
    device const float* window,
    device const float* scale,     // (1,) upstream grad / numel, on device
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    device float* d_x,             // (H, W, C)
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid) / W, w = int(gid) % W;
    if (h >= H) return;
    int plane = H * W * C;
    float s = scale[0];
    for (int c = 0; c < C; c++) {
        float a = 0, b = 0, d = 0;
        for (int k = -radius; k <= radius; k++) {
            int hh = h + k;
            if (hh < 0 || hh >= H) continue;
            float g = window[k + radius];
            int idx = (hh * W + w) * C + c;
            a += g * blurred[0 * plane + idx];
            b += g * blurred[1 * plane + idx];
            d += g * blurred[2 * plane + idx];
        }
        int o = (h * W + w) * C + c;
        d_x[o] = s * (a + 2.0 * x[o] * b + y[o] * d);
    }
}

// ---------------------------------------------------------------------------
// Tiled SSIM + L1: what the training loss needs, in one kernel each way.
//
// The kernels above make four passes over (H, W, C) images and round-trip
// a 5-plane moments buffer, a 3-plane partials buffer and its blurred copy
// through device memory. These load a 16x16 tile and its halo into
// threadgroup memory once per channel and do both blur passes there, so
// only the 3 partial planes the backward needs reach device memory. The
// L1 term reads the same pixels, so it comes along: the forward returns
// per-threadgroup sums of SSIM and |x - y|, the backward the gradient of
// any weighted sum of the two means.
//
// Out-of-image pixels are loaded as 0, which adds exactly the terms the
// bounds-checked loops above add, in the same order, so the SSIM map is
// the same, not merely close.
#define SSIM_TILE 16
#define SSIM_MAX_RADIUS 5
#define SSIM_SPAN (SSIM_TILE + 2 * SSIM_MAX_RADIUS)

// The sum of `v` over the threadgroup, valid in thread 0.
inline float threadgroup_sum(float v, threadgroup float* scratch, uint local_idx,
                             uint simd_idx, uint lane, uint n_simd)
{
    v = simd_sum(v);
    if (lane == 0) scratch[simd_idx] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0;
    if (local_idx == 0) {
        for (uint i = 0; i < n_simd; i++) total += scratch[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void ssim_l1_forward(
    device const float* x,         // (H, W, C)
    device const float* y,         // (H, W, C)
    device const float* window,    // (2r+1,), r <= SSIM_MAX_RADIUS
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    constant bool& want_grad,
    device float* partials,        // (3, H, W, C); untouched unless want_grad
    device float* tile_sums,       // (num_tiles, 2): sum of SSIM, sum of |x - y|
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 tg_count [[threadgroups_per_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]],
    uint local_idx [[thread_index_in_threadgroup]],
    uint simd_idx [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint n_simd [[simdgroups_per_threadgroup]])
{
    threadgroup float sx[SSIM_SPAN * SSIM_SPAN];
    threadgroup float sy[SSIM_SPAN * SSIM_SPAN];
    threadgroup float hm[5][SSIM_SPAN * SSIM_TILE];  // horizontal pass, 5 moments
    threadgroup float scratch[32];

    int r = radius, span = SSIM_TILE + 2 * r;
    int x0 = int(tg_pos.x) * SSIM_TILE, y0 = int(tg_pos.y) * SSIM_TILE;
    int px = x0 + int(local_pos.x), py = y0 + int(local_pos.y);
    bool inside = px < W && py < H;
    int plane = H * W * C;
    uint n_threads = SSIM_TILE * SSIM_TILE;
    float ssim_sum = 0.0, l1_sum = 0.0;

    for (int c = 0; c < C; c++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = local_idx; i < uint(span * span); i += n_threads) {
            int gy = y0 - r + int(i) / span, gx = x0 - r + int(i) % span;
            bool in = gx >= 0 && gx < W && gy >= 0 && gy < H;
            int idx = (gy * W + gx) * C + c;
            sx[i] = in ? x[idx] : 0.0;
            sy[i] = in ? y[idx] : 0.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = local_idx; i < uint(span * SSIM_TILE); i += n_threads) {
            int row = int(i) / SSIM_TILE, col = int(i) % SSIM_TILE;
            float s_x = 0, s_y = 0, s_xx = 0, s_yy = 0, s_xy = 0;
            for (int k = -r; k <= r; k++) {
                float g = window[k + r];
                int j = row * span + col + r + k;
                float xv = sx[j], yv = sy[j];
                s_x += g * xv;
                s_y += g * yv;
                s_xx += g * xv * xv;
                s_yy += g * yv * yv;
                s_xy += g * xv * yv;
            }
            hm[0][i] = s_x; hm[1][i] = s_y; hm[2][i] = s_xx; hm[3][i] = s_yy; hm[4][i] = s_xy;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!inside) continue;

        float mx = 0, my = 0, exx = 0, eyy = 0, exy = 0;
        for (int k = -r; k <= r; k++) {
            float g = window[k + r];
            int j = (int(local_pos.y) + r + k) * SSIM_TILE + int(local_pos.x);
            mx += g * hm[0][j];
            my += g * hm[1][j];
            exx += g * hm[2][j];
            eyy += g * hm[3][j];
            exy += g * hm[4][j];
        }
        float mx2 = mx * mx, my2 = my * my, mxy = mx * my;
        float sxx = exx - mx2, syy = eyy - my2, sxy = exy - mxy;
        float A = 2.0 * mxy + SSIM_C1;
        float B = 2.0 * sxy + SSIM_C2;
        float Cd = mx2 + my2 + SSIM_C1;
        float D = sxx + syy + SSIM_C2;
        float S = (A * B) / (Cd * D);
        ssim_sum += S;
        int centre = (int(local_pos.y) + r) * span + int(local_pos.x) + r;
        l1_sum += abs(sx[centre] - sy[centre]);
        if (want_grad) {
            float inv_cd = 1.0 / (Cd * D);
            int o = (py * W + px) * C + c;
            partials[0 * plane + o] = 2.0 * my * (B - A) * inv_cd - 2.0 * mx * S / Cd + 2.0 * mx * S / D;
            partials[1 * plane + o] = -S / D;
            partials[2 * plane + o] = 2.0 * A * inv_cd;
        }
    }

    float ssim_total = threadgroup_sum(ssim_sum, scratch, local_idx, simd_idx, lane, n_simd);
    float l1_total = threadgroup_sum(l1_sum, scratch, local_idx, simd_idx, lane, n_simd);
    if (local_idx == 0) {
        uint t = tg_pos.y * tg_count.x + tg_pos.x;
        tile_sums[t * 2 + 0] = ssim_total;
        tile_sums[t * 2 + 1] = l1_total;
    }
}

// d/dx of  scales[0] * sum(SSIM map) + scales[1] * sum |x - y|:
//   scales[0] * (G*P0 + 2x G*P1 + y G*P2) + scales[1] * sign(x - y)
// with P the forward's partials (see the header comment of this file).
kernel void ssim_l1_backward(
    device const float* partials,  // (3, H, W, C)
    device const float* x,
    device const float* y,
    device const float* window,
    device const float* scales,    // (2,): upstream grads / numel, on device
    constant int& H,
    constant int& W,
    constant int& C,
    constant int& radius,
    device float* d_x,             // (H, W, C)
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint2 local_pos [[thread_position_in_threadgroup]],
    uint local_idx [[thread_index_in_threadgroup]])
{
    threadgroup float sp[3][SSIM_SPAN * SSIM_SPAN];
    threadgroup float hb[3][SSIM_SPAN * SSIM_TILE];

    int r = radius, span = SSIM_TILE + 2 * r;
    int x0 = int(tg_pos.x) * SSIM_TILE, y0 = int(tg_pos.y) * SSIM_TILE;
    int px = x0 + int(local_pos.x), py = y0 + int(local_pos.y);
    bool inside = px < W && py < H;
    int plane = H * W * C;
    uint n_threads = SSIM_TILE * SSIM_TILE;
    float s_ssim = scales[0], s_l1 = scales[1];

    for (int c = 0; c < C; c++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = local_idx; i < uint(span * span); i += n_threads) {
            int gy = y0 - r + int(i) / span, gx = x0 - r + int(i) % span;
            bool in = gx >= 0 && gx < W && gy >= 0 && gy < H;
            int idx = (gy * W + gx) * C + c;
            sp[0][i] = in ? partials[0 * plane + idx] : 0.0;
            sp[1][i] = in ? partials[1 * plane + idx] : 0.0;
            sp[2][i] = in ? partials[2 * plane + idx] : 0.0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = local_idx; i < uint(span * SSIM_TILE); i += n_threads) {
            int row = int(i) / SSIM_TILE, col = int(i) % SSIM_TILE;
            float a = 0, b = 0, d = 0;
            for (int k = -r; k <= r; k++) {
                float g = window[k + r];
                int j = row * span + col + r + k;
                a += g * sp[0][j];
                b += g * sp[1][j];
                d += g * sp[2][j];
            }
            hb[0][i] = a; hb[1][i] = b; hb[2][i] = d;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!inside) continue;

        float a = 0, b = 0, d = 0;
        for (int k = -r; k <= r; k++) {
            float g = window[k + r];
            int j = (int(local_pos.y) + r + k) * SSIM_TILE + int(local_pos.x);
            a += g * hb[0][j];
            b += g * hb[1][j];
            d += g * hb[2][j];
        }
        int o = (py * W + px) * C + c;
        float xv = x[o], yv = y[o];
        d_x[o] = s_ssim * (a + 2.0 * xv * b + yv * d) + s_l1 * sign(xv - yv);
    }
}
