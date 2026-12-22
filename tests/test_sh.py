import math

import pytest
import torch

from metalsplat.ops.sh import eval_sh
from metalsplat.reference.sh_ref import NUM_SH_COEFFS
from metalsplat.reference.sh_ref import eval_sh as eval_sh_ref

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)


def _random_inputs(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    sh_coeffs = torch.randn(n, NUM_SH_COEFFS, 3, generator=g)
    raw_dirs = torch.randn(n, 3, generator=g)
    dirs = raw_dirs / raw_dirs.norm(dim=-1, keepdim=True)
    return sh_coeffs, dirs


@pytest.mark.parametrize("n", [1, 8, 33])
def test_forward_matches_reference(n):
    sh_coeffs, dirs = _random_inputs(n)

    ref = eval_sh_ref(sh_coeffs, dirs)
    kernel = eval_sh(sh_coeffs.to("mps"), dirs.to("mps"))
    torch.mps.synchronize()

    assert torch.allclose(kernel.cpu(), ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("n", [1, 8, 33])
def test_backward_matches_reference(n):
    sh_coeffs, dirs = _random_inputs(n)

    sh_ref = sh_coeffs.clone().requires_grad_()
    dirs_ref = dirs.clone().requires_grad_()
    out_ref = eval_sh_ref(sh_ref, dirs_ref)

    g = torch.Generator().manual_seed(99)
    upstream = torch.randn(n, 3, generator=g)
    (out_ref * upstream).sum().backward()

    sh_mps = sh_coeffs.to("mps").requires_grad_()
    dirs_mps = dirs.to("mps").requires_grad_()
    out_mps = eval_sh(sh_mps, dirs_mps)
    (out_mps * upstream.to("mps")).sum().backward()
    torch.mps.synchronize()

    assert torch.allclose(sh_mps.grad.cpu(), sh_ref.grad, atol=1e-3, rtol=1e-3)
    assert torch.allclose(dirs_mps.grad.cpu(), dirs_ref.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("active_degree", [0, 1, 2, 3])
def test_active_degree_matches_reference(active_degree):
    sh_coeffs, dirs = _random_inputs(16)

    ref = eval_sh_ref(sh_coeffs, dirs, active_degree)
    kernel = eval_sh(sh_coeffs.to("mps"), dirs.to("mps"), active_degree)
    torch.mps.synchronize()

    assert torch.allclose(kernel.cpu(), ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("active_degree", [0, 1, 2])
def test_inactive_bands_get_zero_gradient(active_degree):
    # The point of progressive growth: coefficients above the active degree
    # must be *frozen*, not merely zero-initialised.
    sh_coeffs, dirs = _random_inputs(12)
    sh_mps = sh_coeffs.to("mps").requires_grad_()

    out = eval_sh(sh_mps, dirs.to("mps"), active_degree)
    out.sum().backward()
    torch.mps.synchronize()

    grad = sh_mps.grad.cpu()
    first_inactive = (active_degree + 1) ** 2
    assert grad[:, :first_inactive, :].abs().sum() > 0  # active bands do learn
    assert torch.count_nonzero(grad[:, first_inactive:, :]) == 0


@pytest.mark.parametrize("stored_degree", [0, 1, 2, 3])
def test_default_active_degree_is_the_stored_degree(stored_degree):
    sh_coeffs, dirs = _random_inputs(8)
    sh_coeffs = sh_coeffs[:, : (stored_degree + 1) ** 2].contiguous()

    ref = eval_sh_ref(sh_coeffs, dirs, stored_degree)
    kernel = eval_sh(sh_coeffs.to("mps"), dirs.to("mps"))
    torch.mps.synchronize()

    assert torch.allclose(kernel.cpu(), ref, atol=1e-3, rtol=1e-3)


def test_active_degree_above_stored_degree_raises():
    sh_coeffs, dirs = _random_inputs(2)
    degree_one = sh_coeffs[:, :4].contiguous().to("mps")
    with pytest.raises(ValueError, match="active_degree=3"):
        eval_sh(degree_one, dirs.to("mps"), 3)


def test_coefficient_count_must_be_a_whole_degree():
    sh_coeffs, dirs = _random_inputs(2)
    with pytest.raises(ValueError, match="not \\(degree\\+1\\)\\^2"):
        eval_sh(sh_coeffs[:, :5].contiguous().to("mps"), dirs.to("mps"))


def test_kernel_never_reads_the_next_gaussians_coefficients():
    # Bypasses eval_sh's validation to exercise the kernel's own guard: at an
    # active degree above what the buffer stores, gaussian 0 used to pick up
    # gaussian 1's coefficients as its missing higher bands.
    from metalsplat.ops.sh import EvalSH

    dirs = torch.nn.functional.normalize(
        torch.tensor([[0.3, 0.4, 0.8]] * 2, device="mps"), dim=-1
    )
    sh = torch.zeros(2, 4, 3, device="mps")
    before = EvalSH.apply(sh, dirs, 3)[0].clone()
    sh[1] = 5.0
    after = EvalSH.apply(sh, dirs, 3)[0]
    torch.mps.synchronize()

    assert torch.equal(before.cpu(), after.cpu())


def test_degree_zero_is_view_independent():
    sh_coeffs, dirs = _random_inputs(8)
    other = -dirs  # look from the opposite side

    a = eval_sh(sh_coeffs.to("mps"), dirs.to("mps"), 0)
    b = eval_sh(sh_coeffs.to("mps"), other.to("mps"), 0)
    torch.mps.synchronize()

    assert torch.allclose(a.cpu(), b.cpu(), atol=1e-6)


def test_sh_basis_is_orthonormal_on_the_sphere():
    """Independent check on the basis constants themselves.

    The kernel is tested against sh_ref, so a wrong constant in *both*
    would agree with itself and pass. Real spherical harmonics are
    orthonormal over the unit sphere:

        (1/4pi) * integral over S^2 of Y_i(d) Y_j(d) dd  =  delta_ij

    which Monte-Carlo integration over uniformly sampled directions
    verifies without reference to any other implementation. This is what
    catches a mistyped degree-3 coefficient.
    """
    torch.manual_seed(0)
    m = 400_000
    d = torch.randn(m, 3, dtype=torch.float64)
    d = d / d.norm(dim=-1, keepdim=True)

    # Recover each basis function by evaluating with a one-hot coefficient
    # vector: eval_sh is linear in the coefficients, so this reads out Y_i.
    basis = []
    for i in range(NUM_SH_COEFFS):
        coeffs = torch.zeros(m, NUM_SH_COEFFS, 3, dtype=torch.float64)
        coeffs[:, i, 0] = 1.0
        basis.append(eval_sh_ref(coeffs, d, active_degree=3)[:, 0])
    y = torch.stack(basis, dim=-1)  # (m, 16)

    gram = 4 * math.pi * (y[:, :, None] * y[:, None, :]).mean(dim=0)  # ~ delta_ij
    identity = torch.eye(NUM_SH_COEFFS, dtype=torch.float64)
    err = (gram - identity).abs().max().item()
    assert err < 0.02, f"SH basis is not orthonormal, max |gram - I| = {err:.4f}"


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_model_supports_every_degree(degree):
    from metalsplat.gaussians import GaussianModel
    from metalsplat.reference.sh_ref import num_sh_coeffs

    n = 12
    means = torch.randn(n, 3, device="mps")
    model = GaussianModel(
        means, colors=torch.rand(n, 3, device="mps"), sh_degree=degree
    ).to("mps")

    if degree == 0:
        assert model.colors.shape == (n, 3)
        return

    assert model.raw_sh.shape == (n, num_sh_coeffs(degree), 3)
    dirs = torch.nn.functional.normalize(torch.randn(n, 3, device="mps"), dim=-1)
    colors = model.colors_from_view(dirs)
    colors.pow(2).sum().backward()
    torch.mps.synchronize()

    assert colors.shape == (n, 3)
    assert torch.isfinite(colors).all()
    assert model.raw_sh.grad is not None and torch.isfinite(model.raw_sh.grad).all()


def test_degree_3_uses_all_sixteen_coefficients():
    # A degree-3 model must give every one of its 16 coefficients real
    # gradient -- if the top band were skipped, coefficients 9..15 would sit
    # at zero forever and degree 3 would silently be degree 2.
    sh_coeffs, dirs = _random_inputs(64, seed=3)
    sh_mps = sh_coeffs.to("mps").requires_grad_()
    eval_sh(sh_mps, dirs.to("mps"), 3).pow(2).sum().backward()
    torch.mps.synchronize()

    per_coeff = sh_mps.grad.abs().sum(dim=(0, 2))
    assert per_coeff.shape == (16,)
    assert (per_coeff > 0).all(), (
        f"coefficients with no gradient: {(per_coeff == 0).nonzero().flatten().tolist()}"
    )


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_colors_from_view_clamped_at_zero():
    # Reference 3DGS clamps SH colour at 0 (with no gradient through the
    # clamp); external viewers do the same, so negative colours must never
    # reach the rasterizer during training.
    from metalsplat.gaussians import GaussianModel

    n = 4
    model = GaussianModel(
        torch.randn(n, 3, device="mps"),
        colors=torch.zeros(n, 3, device="mps"),
        sh_degree=1,
    ).to("mps")
    with torch.no_grad():
        model.raw_sh[:, 2, :] = 5.0  # strongly z-dependent
    dirs = torch.tensor([[0.0, 0.0, -1.0]] * n, device="mps")
    colors = model.colors_from_view(dirs)
    colors.sum().backward()
    torch.mps.synchronize()

    assert (colors == 0).all()
    assert (model.raw_sh.grad == 0).all()


def _colors_ref(sh_coeffs, means, cam, active_degree):
    """The unfused composition the renderers used: normalize, eval, clamp."""
    dirs = torch.nn.functional.normalize(means - cam, dim=-1)
    return (eval_sh_ref(sh_coeffs, dirs, active_degree) + 0.5).clamp_min(0.0)


@pytest.mark.parametrize(
    "stored,active", [(0, 0), (1, 1), (2, 1), (3, 0), (3, 2), (3, 3)]
)
def test_sh_colors_matches_the_unfused_composition(stored, active):
    from metalsplat.ops.sh import sh_colors

    g = torch.Generator().manual_seed(stored * 4 + active)
    n = 3000
    # Large enough coefficients that a good share of channels clamp at 0.
    sh = torch.randn(n, (stored + 1) ** 2, 3, generator=g) * 2.0
    means = torch.randn(n, 3, generator=g) * 2.0
    cam = torch.tensor([0.3, -4.0, 1.5])
    up = torch.randn(n, 3, generator=g)

    ref_in = [sh.clone().requires_grad_(), means.clone().requires_grad_()]
    ref = _colors_ref(ref_in[0], ref_in[1], cam, active)
    (ref * up).sum().backward()
    assert (ref == 0).float().mean() > 0.05  # the clamp is exercised

    mps_in = [sh.to("mps").requires_grad_(), means.to("mps").requires_grad_()]
    out = sh_colors(mps_in[0], mps_in[1], cam.to("mps"), active)
    (out * up.to("mps")).sum().backward()

    torch.testing.assert_close(out.detach().cpu(), ref.detach(), rtol=1e-5, atol=1e-5)
    d_sh = mps_in[0].grad.cpu()
    torch.testing.assert_close(d_sh, ref_in[0].grad, rtol=1e-5, atol=1e-5)
    # Inactive bands get exactly zero, not merely small, gradient.
    assert (d_sh[:, (active + 1) ** 2 :] == 0).all()
    # At degree 0 the colour ignores the direction: the reference gives the
    # means no gradient at all, the kernel zeros.
    want = ref_in[1].grad if ref_in[1].grad is not None else torch.zeros_like(means)
    torch.testing.assert_close(mps_in[1].grad.cpu(), want, rtol=1e-4, atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("degree", [1, 3])
def test_rest_grad_false_zeroes_only_the_bands_above_dc(degree):
    from metalsplat.ops.sh import sh_colors

    g = torch.Generator().manual_seed(degree)
    sh = torch.randn(200, (degree + 1) ** 2, 3, generator=g).to("mps")
    means = torch.randn(200, 3, generator=g).to("mps")
    cam = torch.tensor([0.0, 0.0, 5.0], device="mps")
    w = torch.randn(200, 3, generator=g).to("mps")

    def run(rest_grad):
        c, m = sh.clone().requires_grad_(), means.clone().requires_grad_()
        out = sh_colors(c, m, cam, degree, rest_grad=rest_grad)
        (out * w).sum().backward()
        return out.detach(), c.grad, m.grad

    full, dc = run(True), run(False)
    assert torch.equal(dc[0], full[0])  # same colours
    assert torch.equal(dc[2], full[2])  # same gradient to the means
    assert torch.equal(dc[1][:, 0], full[1][:, 0])
    assert full[1][:, 1:].abs().max() > 0
    assert (dc[1][:, 1:] == 0).all()
