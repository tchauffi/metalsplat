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
