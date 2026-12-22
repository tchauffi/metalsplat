"""The fused Metal SSIM and SparseAdam kernels against their PyTorch
versions, which are the oracles (metalsplat.losses._ssim_torch and
SparseAdam(fused=False))."""

import pytest
import torch

from metalsplat.losses import _ssim_torch, gaussian_splatting_loss, ssim
from metalsplat.ops.ssim import fused_ssim
from metalsplat.optim import SparseAdam, sh_lr_scale

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)


def _pair(h, w, c, seed=0):
    g = torch.Generator().manual_seed(seed)
    target = torch.rand(h, w, c, generator=g)
    pred = (target + 0.1 * torch.randn(h, w, c, generator=g)).clamp(0, 1)
    return pred.to("mps"), target.to("mps")


@pytest.mark.parametrize("shape", [(64, 64, 3), (37, 53, 3), (5, 7, 1), (3, 3, 3)])
def test_fused_ssim_matches_torch_value_and_gradient(shape):
    pred, target = _pair(*shape)
    pred_ref = pred.clone().requires_grad_(True)
    pred_fused = pred.clone().requires_grad_(True)

    ref = _ssim_torch(pred_ref, target)
    out = fused_ssim(pred_fused, target)
    (ref * 3.0).backward()  # a non-unit upstream gradient
    (out * 3.0).backward()

    # Both are float32 with different summation orders (separable vs 2D
    # window); measured against a float64 SSIM the fused one is the more
    # accurate of the two, so the bound here is float32 noise, relative to
    # the gradient's scale rather than per element (elements near zero
    # differ in their last digits).
    assert abs(ref.item() - out.item()) < 1e-5
    err = (pred_fused.grad - pred_ref.grad).abs().max()
    assert err <= 1e-3 * pred_ref.grad.abs().max()


def test_fused_ssim_other_window():
    pred, target = _pair(40, 30, 3)
    ref = _ssim_torch(pred, target, window_size=7, sigma=1.0)
    out = fused_ssim(pred, target, window_size=7, sigma=1.0)
    assert abs(ref.item() - out.item()) < 1e-6


def test_fused_ssim_identical_images_is_one():
    _, target = _pair(32, 32, 3)
    assert abs(fused_ssim(target, target).item() - 1.0) < 1e-5


def test_ssim_dispatches_and_falls_back():
    pred, target = _pair(16, 16, 3)
    # Target needing a gradient is outside the kernel; the fallback must
    # still give it one.
    target = target.clone().requires_grad_(True)
    ssim(pred, target).backward()
    assert target.grad is not None
    assert (
        abs(ssim(pred, target, fused=False).item() - ssim(pred, target.detach()).item())
        < 1e-6
    )


def test_loss_fused_matches_torch():
    pred, target = _pair(48, 48, 3)
    a = gaussian_splatting_loss(pred, target, fused_ssim=True)
    b = gaussian_splatting_loss(pred, target, fused_ssim=False)
    assert abs(a.item() - b.item()) < 1e-6


def _params(seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(50, 3, generator=g)
    sh = torch.randn(50, 16, 3, generator=g)
    opac = torch.randn(50, generator=g)
    return [torch.nn.Parameter(t.to("mps")) for t in (means, sh, opac)]


def _opt(params, fused):
    means, sh, opac = params
    return SparseAdam(
        [
            {"params": [means], "lr": 1e-2},
            {"params": [sh], "lr": 2.5e-3, "lr_scale": sh_lr_scale(sh)},
            {"params": [opac], "lr": 5e-2},
        ],
        fused=fused,
    )


def test_fused_sparse_adam_matches_torch_over_many_steps():
    fused_params, ref_params = _params(), _params()
    fused_opt, ref_opt = _opt(fused_params, True), _opt(ref_params, False)
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        visible = (torch.rand(50, generator=g) < 0.4).to("mps")
        grads = [torch.randn(p.shape, generator=g).to("mps") for p in fused_params]
        for p, q, gr in zip(fused_params, ref_params, grads):
            p.grad, q.grad = gr.clone(), gr.clone()
        fused_opt.step(visible)
        ref_opt.step(visible)

    for p, q in zip(fused_params, ref_params):
        # Float32 rounding only (the kernel's fused multiply-adds).
        assert torch.allclose(p, q, rtol=1e-4, atol=1e-5)
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.allclose(
                fused_opt.state[p][key], ref_opt.state[q][key], rtol=1e-4, atol=1e-6
            )
        assert float(fused_opt.state[p]["step"]) == 50.0


def test_fused_sparse_adam_leaves_invisible_rows_untouched():
    params = _params()
    opt = _opt(params, True)
    before = [p.detach().clone() for p in params]
    visible = torch.zeros(50, dtype=torch.bool, device="mps")
    visible[::3] = True
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step(visible)
    for p, b in zip(params, before):
        assert torch.equal(p[~visible], b[~visible])
        assert torch.equal(
            opt.state[p]["exp_avg"][~visible], torch.zeros_like(b[~visible])
        )
        assert not torch.equal(p[visible], b[visible])


@pytest.mark.parametrize("shape", [(800, 800, 3), (37, 53, 3), (5, 7, 1)])
def test_fused_training_loss_matches_torch(shape):
    """gaussian_splatting_loss computes SSIM and L1 in one tiled kernel each
    way on MPS: same value and pred gradient as the PyTorch version."""
    from metalsplat.losses import gaussian_splatting_loss

    g = torch.Generator().manual_seed(sum(shape))
    target = torch.rand(*shape, generator=g)
    # A render close to the target, with exact ties so L1's sign(0) is hit.
    pred = (target + torch.randn(*shape, generator=g) * 0.05).clamp(0, 1)
    pred[: shape[0] // 3] = target[: shape[0] // 3]

    def run(p, t, fused):
        p = p.clone().requires_grad_()
        loss = gaussian_splatting_loss(p, t, fused_ssim=fused)
        loss.backward()
        return loss.detach().cpu(), p.grad.cpu()

    want = run(pred.to("mps"), target.to("mps"), False)
    got = run(pred.to("mps"), target.to("mps"), True)
    torch.testing.assert_close(got[0], want[0], rtol=1e-5, atol=1e-6)
    # Relative to the largest gradient: it scales as 1/numel, and where L1's is
    # zero what is left of SSIM's cancels down to rounding noise.
    atol = 5e-6 * want[1].abs().max().item()
    torch.testing.assert_close(got[1], want[1], rtol=0, atol=atol)


def test_fused_ssim_and_l1_each_alone():
    """Using only one of the two outputs: the other's gradient is zero."""
    from metalsplat.ops.ssim import fused_ssim_and_l1

    g = torch.Generator().manual_seed(0)
    pred = torch.rand(40, 30, 3, generator=g).to("mps")
    target = torch.rand(40, 30, 3, generator=g).to("mps")
    for k, want_fn in (
        (0, lambda p: _ssim_torch(p, target)),
        (1, lambda p: (p - target).abs().mean()),
    ):
        p = pred.clone().requires_grad_()
        fused_ssim_and_l1(p, target)[k].backward()
        q = pred.clone().requires_grad_()
        want_fn(q).backward()
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-8)


def test_tiled_ssim_matches_the_four_pass_kernels():
    """The tiled kernel adds the same terms in the same order per pixel, so
    its value equals the four-pass kernels' up to the mean's summation."""
    from metalsplat.ops.ssim import FusedSSIM, fused_ssim

    g = torch.Generator().manual_seed(2)
    pred = torch.rand(123, 97, 3, generator=g).to("mps").requires_grad_()
    target = torch.rand(123, 97, 3, generator=g).to("mps")
    old = FusedSSIM.apply(pred, target, 11, 1.5)
    (d_old,) = torch.autograd.grad(old, pred)
    new = fused_ssim(pred, target)
    (d_new,) = torch.autograd.grad(new, pred)
    torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(d_new, d_old, rtol=1e-5, atol=1e-10)
