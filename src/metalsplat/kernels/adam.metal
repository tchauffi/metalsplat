// Fused sparse Adam step for metalsplat.optim.SparseAdam: one thread per
// parameter element, over all of each row or a sub-range of it (SH bands
// on their own schedule). Rows whose `visible` flag is false are left untouched
// -- parameter and both moments -- exactly as the PyTorch version does with
// index_select/index_copy_, but without materialising the visible row
// indices (a nonzero() that syncs the CPU with the GPU) or the gathered
// copies, and in one launch instead of ~15 per parameter.
//
// Same arithmetic, same order, as the PyTorch version:
//   m = b1 m + (1-b1) g;  v = b2 v + (1-b2) g^2
//   p -= lr/bc1 * scale * m / (sqrt(v / bc2) + eps)
#include <metal_stdlib>
using namespace metal;

kernel void sparse_adam_step(
    device float* param,             // (N, D) flattened
    device const float* grad,         // (N, D)
    device float* exp_avg,            // (N, D)
    device float* exp_avg_sq,         // (N, D)
    device const bool* visible,       // (N,)
    device const float* lr_scale,     // (D,) per-element multiplier; read only if has_scale
    constant bool& has_scale,
    constant uint& D,                 // elements per gaussian
    constant uint& first,             // the elements [first, first + count) of
    constant uint& count,             //   each row to update; threads = N * count
    constant float& step_size,        // lr / bias_correction1
    constant float& bias_correction2,
    constant float& beta1,
    constant float& beta2,
    constant float& eps,
    uint gid [[thread_position_in_grid]])
{
    uint row = gid / count, col = first + gid % count;
    if (!visible[row]) return;

    gid = row * D + col;

    float g = grad[gid];
    float m = beta1 * exp_avg[gid] + (1.0 - beta1) * g;
    float v = beta2 * exp_avg_sq[gid] + (1.0 - beta2) * g * g;
    exp_avg[gid] = m;
    exp_avg_sq[gid] = v;

    float denom = sqrt(v / bias_correction2) + eps;
    float update = (m / denom) * step_size;
    if (has_scale) {
        update *= lr_scale[col];
    }
    param[gid] -= update;
}
