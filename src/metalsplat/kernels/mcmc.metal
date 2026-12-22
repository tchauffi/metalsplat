// 3DGS-MCMC position noise (metalsplat.strategy.MCMCStrategy.inject_noise)
// in one launch: one thread per gaussian reads its raw quaternion, scales
// and opacity and moves its mean by
//
//     R diag(s^2) R^T (n * gate * scaler),   n ~ N(0, I3)
//     gate = sigmoid(100 ((1 - opacity) - 0.995))
//
// The PyTorch version builds every gaussian's 3x3 covariance with ~30
// launches and several (N, 3, 3) temporaries each step; it was 7.4 of the
// 8.4 ms an MCMC step costs over a default-strategy one (lego, 245k).
//
// The normals come from a stateless counter-based generator: a PCG hash of
// (seed, gaussian index) feeding Box-Muller. Different stream from
// torch.randn_like, same distribution. With has_noise the caller supplies
// n instead (tests compare against the PyTorch formula that way).
#include <metal_stdlib>
using namespace metal;
#include "common.metal"

inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform in (0, 1): never 0, so log() in Box-Muller stays finite.
inline float uniform01(uint h) {
    return (float(h >> 8) + 0.5) * (1.0 / 16777216.0);
}

kernel void mcmc_perturb_positions(
    device float* means,                 // (N, 3), updated in place
    device const float* raw_quats,       // (N, 4) unnormalised (w, x, y, z)
    device const float* raw_scales,      // (N, scale_axes) log scales
    device const float* raw_opacities,   // (N,) logits
    device const float* noise_in,        // (N, 3); read only if has_noise
    constant bool& has_noise,
    constant uint& n,
    constant uint& scale_axes,           // 3 (3DGS) or 2 (2DGS: no normal extent)
    constant uint& seed0,
    constant uint& seed1,
    constant float& scaler,              // means lr x noise_lr
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;

    float opacity = 1.0 / (1.0 + exp(-raw_opacities[gid]));
    float gate = 1.0 / (1.0 + exp(-100.0 * ((1.0 - opacity) - 0.995)));
    float k = gate * scaler;
    if (k == 0.0) return;  // exactly no displacement; skip the RNG

    float3 noise;
    if (has_noise) {
        noise = float3(noise_in[3 * gid], noise_in[3 * gid + 1], noise_in[3 * gid + 2]);
    } else {
        uint base = pcg_hash(seed0 ^ pcg_hash(gid * 4u + seed1));
        float u1 = uniform01(pcg_hash(base + 1u));
        float u2 = uniform01(pcg_hash(base + 2u));
        float u3 = uniform01(pcg_hash(base + 3u));
        float u4 = uniform01(pcg_hash(base + 4u));
        float r1 = sqrt(-2.0 * log(u1)), r2 = sqrt(-2.0 * log(u3));
        const float two_pi = 6.28318530718;
        noise = float3(r1 * cos(two_pi * u2), r1 * sin(two_pi * u2), r2 * cos(two_pi * u4));
    }

    float4 q = float4(raw_quats[4 * gid], raw_quats[4 * gid + 1],
                      raw_quats[4 * gid + 2], raw_quats[4 * gid + 3]);
    q /= max(length(q), 1e-8);
    float3x3 R = quat_to_rotmat(q.x, q.y, q.z, q.w);

    float3 s2;
    s2.x = exp(2.0 * raw_scales[scale_axes * gid]);
    s2.y = exp(2.0 * raw_scales[scale_axes * gid + 1]);
    s2.z = scale_axes == 3 ? exp(2.0 * raw_scales[scale_axes * gid + 2]) : 0.0;

    float3 d = R * (s2 * (transpose(R) * (noise * k)));
    means[3 * gid] += d.x;
    means[3 * gid + 1] += d.y;
    means[3 * gid + 2] += d.z;
}
