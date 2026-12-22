// 2DGS's normal-consistency loss, forward + backward in one launch each.
// Mirrors metalsplat.losses._normal_consistency_torch, which explains the
// loss and is the oracle these kernels are tested against:
//
//   e = depth / alpha (0 where uncovered),  P = ray(pixel) * e
//   c = cross(P[down] - P[up], P[right] - P[left]),  pseudo = c / |c|
//   loss = mean over interior pixels of 1 - alpha * dot(pseudo, R normal)
#include <metal_stdlib>
using namespace metal;

#include "common.metal"

constant float ALPHA_EPS = 1e-6;   // losses.ALPHA_EPS
constant float NORM_EPS = 1e-12;   // torch.nn.functional.normalize's

struct View {
    device const float* depth;   // (H,W)
    device const float* alpha;   // (H,W)
    constant float* intrinsics;  // fx, fy, cx, cy
    int width;
};

inline float3 pixel_ray(thread const View& v, int2 p) {
    return float3((float(p.x) + 0.5 - v.intrinsics[2]) / v.intrinsics[0],
                  (float(p.y) + 0.5 - v.intrinsics[3]) / v.intrinsics[1], 1.0);
}

inline float3 surface_point(thread const View& v, int2 p) {
    int i = p.y * v.width + p.x;
    return v.alpha[i] > ALPHA_EPS ? pixel_ray(v, p) * (v.depth[i] / v.alpha[i]) : float3(0.0);
}

// The two finite differences at interior pixel `p` and their cross product.
inline float3 surface_cross(thread const View& v, int2 p, thread float3& d_row, thread float3& d_col) {
    d_row = surface_point(v, p + int2(0, 1)) - surface_point(v, p - int2(0, 1));
    d_col = surface_point(v, p + int2(1, 0)) - surface_point(v, p - int2(1, 0));
    return cross(d_row, d_col);
}

inline float3 load3(device const float* a, int i) {
    return float3(a[i * 3 + 0], a[i * 3 + 1], a[i * 3 + 2]);
}

kernel void normal_consistency_forward(
    device const float* normal,       // (H,W,3) world space
    device const float* depth,
    device const float* alpha,
    constant float* rwc,               // (9,) row-major world-to-camera rotation
    constant float* intrinsics,
    constant int& width,
    device float* out_loss,              // (H-2, W-2)
    uint2 gid [[thread_position_in_grid]])
{
    View v = {depth, alpha, intrinsics, width};
    int2 p = int2(gid) + 1;
    int i = p.y * width + p.x;
    float3 d_row, d_col;
    float3 c = surface_cross(v, p, d_row, d_col);
    float3 n_cam = mat3_from_rowmajor(rwc) * load3(normal, i);
    out_loss[gid.y * uint(width - 2) + gid.x] =
        1.0 - alpha[i] * (dot(c, n_cam) / max(length(c), NORM_EPS));
}

// d(loss)/d(d_row), d(loss)/d(d_col) at pixel `p`; zero outside the interior.
inline void difference_grads(thread const View& v, device const float* normal, float3x3 R,
                             int height, float scale, int2 p,
                             thread float3& g_row, thread float3& g_col)
{
    g_row = float3(0.0); g_col = float3(0.0);
    if (p.x < 1 || p.y < 1 || p.x >= v.width - 1 || p.y >= height - 1) return;
    int i = p.y * v.width + p.x;
    float3 d_row, d_col;
    float3 c = surface_cross(v, p, d_row, d_col);
    float3 g = (-scale * v.alpha[i]) * (R * load3(normal, i));
    float len = length(c);
    float3 g_c = g / NORM_EPS;
    if (len > NORM_EPS) {
        float3 n = c / len;
        g_c = (g - n * dot(n, g)) / len;
    }
    g_row = cross(d_col, g_c);
    g_col = cross(g_c, d_row);
}

// One thread per pixel, gathering the gradient of the four interior pixels
// whose differences read this pixel's depth.
kernel void normal_consistency_backward(
    device const float* normal,
    device const float* depth,
    device const float* alpha,
    constant float* rwc,
    constant float* intrinsics,
    constant int& width,
    constant int& height,
    device const float* scale,          // (1,) upstream gradient / interior pixels
    device float* d_normal,               // (H,W,3), every entry written
    device float* d_depth,                 // (H,W), every entry written
    device float* d_alpha,                 // (H,W), likewise; through e = depth / alpha only
    uint2 gid [[thread_position_in_grid]])
{
    View v = {depth, alpha, intrinsics, width};
    float3x3 R = mat3_from_rowmajor(rwc);
    int2 p = int2(gid);
    int i = p.y * width + p.x;

    float3 dn = float3(0.0);
    if (p.x >= 1 && p.y >= 1 && p.x < width - 1 && p.y < height - 1) {
        float3 d_row, d_col;
        float3 c = surface_cross(v, p, d_row, d_col);
        dn = (-scale[0] * alpha[i]) * (transpose(R) * (c / max(length(c), NORM_EPS)));
    }
    d_normal[i * 3 + 0] = dn.x;
    d_normal[i * 3 + 1] = dn.y;
    d_normal[i * 3 + 2] = dn.z;

    float dd = 0.0;
    if (alpha[i] > ALPHA_EPS) {
        float3 total = float3(0.0), g_row, g_col;
        difference_grads(v, normal, R, height, scale[0], p - int2(0, 1), g_row, g_col);
        total += g_row;
        difference_grads(v, normal, R, height, scale[0], p + int2(0, 1), g_row, g_col);
        total -= g_row;
        difference_grads(v, normal, R, height, scale[0], p - int2(1, 0), g_row, g_col);
        total += g_col;
        difference_grads(v, normal, R, height, scale[0], p + int2(1, 0), g_row, g_col);
        total -= g_col;
        dd = dot(total, pixel_ray(v, p)) / alpha[i];
    }
    d_depth[i] = dd;
    d_alpha[i] = alpha[i] > ALPHA_EPS ? -dd * depth[i] / alpha[i] : 0.0;
}
