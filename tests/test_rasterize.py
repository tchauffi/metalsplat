import math

import pytest
import torch

from metalsplat.ops.rasterize import rasterize_gaussians
from metalsplat.reference.rasterize_ref import (
    rasterize_gaussians as rasterize_gaussians_ref,
)

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)

W = H = 32


def _random_scene(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    means2d = torch.rand(n, 2, generator=g) * torch.tensor([W, H])
    depths = torch.rand(n, generator=g) * 5.0 + 1.0
    # keep conics well-conditioned (moderate, positive-definite-ish spread)
    raw = torch.rand(n, generator=g) * 0.15 + 0.05
    conics = torch.stack([1.0 / raw, torch.zeros(n), 1.0 / raw], dim=-1)
    opacities = torch.rand(n, generator=g) * 0.6 + 0.3
    colors = torch.rand(n, 3, generator=g)
    radii = torch.full((n,), 8.0)
    valid = torch.ones(n)
    return means2d, depths, conics, opacities, colors, radii, valid


@pytest.mark.parametrize("n", [1, 5, 40])
def test_forward_matches_reference(n):
    means2d, depths, conics, opacities, colors, radii, valid = _random_scene(n)

    ref_image = rasterize_gaussians_ref(
        means2d, depths, conics, opacities, colors, valid, W, H
    )

    kernel_image = rasterize_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
    )
    torch.mps.synchronize()

    assert torch.allclose(kernel_image.cpu(), ref_image, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("n", [1, 5, 40])
def test_backward_matches_reference(n):
    means2d, depths, conics, opacities, colors, radii, valid = _random_scene(n)

    means2d_ref = means2d.clone().requires_grad_()
    conics_ref = conics.clone().requires_grad_()
    opacities_ref = opacities.clone().requires_grad_()
    colors_ref = colors.clone().requires_grad_()

    ref_image = rasterize_gaussians_ref(
        means2d_ref, depths, conics_ref, opacities_ref, colors_ref, valid, W, H
    )

    g = torch.Generator().manual_seed(7)
    upstream = torch.randn(H, W, 3, generator=g)
    loss_ref = (ref_image * upstream).sum()
    loss_ref.backward()

    means2d_mps = means2d.to("mps").requires_grad_()
    conics_mps = conics.to("mps").requires_grad_()
    opacities_mps = opacities.to("mps").requires_grad_()
    colors_mps = colors.to("mps").requires_grad_()

    kernel_image = rasterize_gaussians(
        means2d_mps,
        depths.to("mps"),
        conics_mps,
        opacities_mps,
        colors_mps,
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
    )
    loss = (kernel_image * upstream.to("mps")).sum()
    loss.backward()
    torch.mps.synchronize()

    assert torch.allclose(
        means2d_mps.grad.cpu(), means2d_ref.grad, atol=2e-2, rtol=2e-2
    )
    assert torch.allclose(conics_mps.grad.cpu(), conics_ref.grad, atol=2e-2, rtol=2e-2)
    assert torch.allclose(
        opacities_mps.grad.cpu(), opacities_ref.grad, atol=2e-2, rtol=2e-2
    )
    assert torch.allclose(colors_mps.grad.cpu(), colors_ref.grad, atol=2e-2, rtol=2e-2)


def test_saturated_pixel_matches_reference():
    # Front to back at the centre pixel: 0.99 leaves T=0.01, 0.5 leaves
    # T=0.005, and the third (0.99) would take T to 5e-5 < 1e-4, so the
    # kernel stops *without* compositing it. The reference used to composite
    # it anyway (a weight of ~5e-3 of pure blue), below the other tests'
    # 2e-3-per-pixel tolerance on most pixels but a real divergence.
    n = 3
    means2d = torch.full((n, 2), 8.5)
    depths = torch.tensor([1.0, 2.0, 3.0])
    conics = torch.tensor([[0.01, 0.0, 0.01]] * n)
    opacities = torch.tensor([0.99, 0.5, 0.99])
    colors = torch.eye(3)
    radii = torch.full((n,), 30.0)
    valid = torch.ones(n)

    params_ref = [t.clone().requires_grad_() for t in (means2d, conics, opacities)]
    colors_ref = colors.clone().requires_grad_()
    ref = rasterize_gaussians_ref(
        params_ref[0], depths, params_ref[1], params_ref[2], colors_ref, valid, 16, 16
    )
    params_mps = [t.to("mps").requires_grad_() for t in (means2d, conics, opacities)]
    colors_mps = colors.to("mps").requires_grad_()
    kernel = rasterize_gaussians(
        params_mps[0],
        depths.to("mps"),
        params_mps[1],
        params_mps[2],
        colors_mps,
        radii.to("mps"),
        valid.to("mps"),
        16,
        16,
    )
    ref.sum().backward()
    kernel.sum().backward()
    torch.mps.synchronize()

    assert kernel[8, 8, 2].item() == 0.0  # the exhausting gaussian is dropped
    assert torch.allclose(kernel.cpu(), ref, atol=1e-5)
    for p_mps, p_ref in zip(params_mps + [colors_mps], params_ref + [colors_ref]):
        assert torch.allclose(p_mps.grad.cpu(), p_ref.grad, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("n", [1, 5, 40])
def test_depth_matches_reference(n):
    means2d, depths, conics, opacities, colors, radii, valid = _random_scene(n)

    _, ref_depth = rasterize_gaussians_ref(
        means2d, depths, conics, opacities, colors, valid, W, H, return_depth=True
    )

    _, kernel_depth, _ = rasterize_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        return_aux=True,
    )
    torch.mps.synchronize()

    assert torch.allclose(kernel_depth.cpu(), ref_depth, atol=2e-3, rtol=2e-3)


def test_depth_picks_the_nearer_of_two_opaque_gaussians():
    # Two gaussians stacked at the same pixel, one at z=1 and one at z=9,
    # both wide enough (small conic -> large sigma) that alpha at the centre
    # pixel is ~0.99 rather than falling off. Front-to-back compositing then
    # gives the near one nearly all the weight, so expected depth sits close
    # to 1, far below the naive 5.0 midpoint.
    means2d = torch.tensor([[W / 2, H / 2], [W / 2, H / 2]])
    depths = torch.tensor([1.0, 9.0])
    conics = torch.tensor([[0.01, 0.0, 0.01], [0.01, 0.0, 0.01]])
    opacities = torch.tensor([0.99, 0.99])
    colors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    radii = torch.tensor([16.0, 16.0])
    valid = torch.tensor([1.0, 1.0])

    _, depth, final_T = rasterize_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        return_aux=True,
    )
    torch.mps.synchronize()

    centre_depth = depth[H // 2, W // 2].item()
    centre_alpha = 1.0 - final_T[H // 2, W // 2].item()
    normalised = centre_depth / centre_alpha
    assert 1.0 <= normalised < 1.5  # dominated by the near gaussian


def test_abs_grad_accum_mutates_in_place():
    means2d, depths, conics, opacities, colors, radii, valid = _random_scene(5)
    means2d_mps = means2d.to("mps").requires_grad_()

    abs_accum = torch.zeros(5, device="mps")
    accum_before = abs_accum  # same object, to check in-place semantics

    image = rasterize_gaussians(
        means2d_mps,
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        abs_grad_accum=abs_accum,
    )
    image.sum().backward()
    torch.mps.synchronize()

    assert abs_accum is accum_before
    assert (abs_accum > 0).any()


def test_abs_grad_accum_avoids_sign_cancellation():
    # One large gaussian covering most of the image, so many pixels
    # contribute to its d_means2d. A checkerboard upstream gradient makes
    # neighboring pixels pull its position in opposite directions --
    # exactly the case where the *signed* sum (means2d.grad) cancels but
    # the abs-accumulated sum (AbsGS-style) should not.
    means2d = torch.tensor([[W / 2, H / 2]])
    depths = torch.tensor([1.0])
    conics = torch.tensor([[1.0 / 100.0, 0.0, 1.0 / 100.0]])  # wide spread
    opacities = torch.tensor([0.9])
    colors = torch.tensor([[0.5, 0.5, 0.5]])
    radii = torch.tensor([30.0])
    valid = torch.tensor([1.0])

    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    checkerboard = torch.where((xs + ys) % 2 == 0, 1.0, -1.0)
    upstream = checkerboard[:, :, None].expand(H, W, 3).contiguous()

    means2d_mps = means2d.to("mps").requires_grad_()
    abs_accum = torch.zeros(1, device="mps")

    image = rasterize_gaussians(
        means2d_mps,
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        abs_grad_accum=abs_accum,
    )
    (image * upstream.to("mps")).sum().backward()
    torch.mps.synchronize()

    signed_grad_norm = means2d_mps.grad.norm().item()
    abs_accum_value = abs_accum.item()
    assert (
        abs_accum_value > signed_grad_norm * 2
    )  # abs-sum meaningfully exceeds the cancelled signed sum


@pytest.mark.parametrize("n", [300, 800])
def test_backward_matches_reference_with_many_gaussians_per_tile(n):
    """More gaussians in one tile than the backward kernel's batch size.

    The backward stages the tile's gaussians into threadgroup memory 256 at
    a time, so a tile holding more than that runs the batch loop more than
    once. Every other test here puts at most a few dozen gaussians on a
    32x32 image, so the multi-batch path never ran -- while a real scene
    averages several hundred per tile.
    """
    g = torch.Generator().manual_seed(n)
    # All centres inside one 16x16 tile, so they pile into the same bin.
    means2d = torch.rand(n, 2, generator=g) * 12.0 + 2.0
    depths = torch.rand(n, generator=g) * 10.0 + 0.5
    raw = torch.rand(n, generator=g) * 4.0 + 2.0
    conics = torch.stack([1.0 / raw, torch.zeros(n), 1.0 / raw], dim=-1)
    # Low opacities so transmittance survives deep into the list rather than
    # saturating after the first few gaussians.
    opacities = torch.rand(n, generator=g) * 0.05 + 0.01
    colors = torch.rand(n, 3, generator=g)
    radii = torch.full((n,), 8.0)
    valid = torch.ones(n)

    means2d_ref = means2d.clone().requires_grad_()
    conics_ref = conics.clone().requires_grad_()
    opacities_ref = opacities.clone().requires_grad_()
    colors_ref = colors.clone().requires_grad_()
    img_ref = rasterize_gaussians_ref(
        means2d_ref, depths, conics_ref, opacities_ref, colors_ref, valid, W, H
    )
    grad_out = torch.rand(*img_ref.shape, generator=g)
    (img_ref * grad_out).sum().backward()

    means2d_mps = means2d.to("mps").requires_grad_()
    conics_mps = conics.to("mps").requires_grad_()
    opacities_mps = opacities.to("mps").requires_grad_()
    colors_mps = colors.to("mps").requires_grad_()
    img = rasterize_gaussians(
        means2d_mps,
        depths.to("mps"),
        conics_mps,
        opacities_mps,
        colors_mps,
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
    )
    (img * grad_out.to("mps")).sum().backward()
    torch.mps.synchronize()

    assert torch.allclose(img.cpu(), img_ref, atol=1e-4), "forward disagrees"
    for name, got, want in (
        ("colors", colors_mps.grad, colors_ref.grad),
        ("opacities", opacities_mps.grad, opacities_ref.grad),
        ("conics", conics_mps.grad, conics_ref.grad),
        ("means2d", means2d_mps.grad, means2d_ref.grad),
    ):
        assert torch.allclose(got.cpu(), want, atol=2e-3, rtol=2e-2), (
            f"{name} gradient disagrees"
        )


@pytest.mark.parametrize("tile_size", [4, 8])
def test_backward_independent_of_tile_size(tile_size):
    # Enough gaussians that a tile's list is longer than the tile_size^2
    # threads of a small threadgroup, so the backward's shared-memory
    # staging has to cover more slots than there are threads.
    n = 1500
    means2d, depths, conics, opacities, colors, radii, valid = _random_scene(n)
    opacities = opacities * 0.1  # keep T from saturating before the tail

    def grads(ts):
        inputs = [
            t.to("mps").requires_grad_() for t in (means2d, conics, opacities, colors)
        ]
        image = rasterize_gaussians(
            inputs[0],
            depths.to("mps"),
            inputs[1],
            inputs[2],
            inputs[3],
            radii.to("mps"),
            valid.to("mps"),
            W,
            H,
            tile_size=ts,
        )
        (image * torch.linspace(0, 1, 3, device="mps")).sum().backward()
        torch.mps.synchronize()
        return [t.grad.cpu() for t in inputs]

    for got, expected in zip(grads(tile_size), grads(16)):
        assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)


def test_opaque_gaussian_is_not_cut_at_a_tile_border():
    # sigma 2.6 at x=8: the 3-sigma box stops at x=15.8, inside tile 0, but
    # at opacity 0.99 alpha stays above 1/255 out to ~3.33 sigma, so pixel
    # column 16 (tile 1, 3.27 sigma out) still receives colour. A fixed
    # 3-sigma box left that pixel black: a hard edge along the tile border.
    sigma = 2.6
    means2d = torch.tensor([[8.0, 8.0]])
    depths = torch.tensor([2.0])
    conics = torch.tensor([[1.0 / sigma**2, 0.0, 1.0 / sigma**2]])
    opacities = torch.tensor([0.99])
    colors = torch.ones(1, 3)
    radii = torch.tensor([9.0])
    valid = torch.ones(1)

    ref = rasterize_gaussians_ref(
        means2d, depths, conics, opacities, colors, valid, W, H
    )
    got = rasterize_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        opacities.to("mps"),
        colors.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        tile_size=16,
    ).cpu()
    torch.mps.synchronize()

    assert ref[8, 16, 0] > 0.0
    assert got[8, 16, 0] == pytest.approx(ref[8, 16, 0].item(), rel=1e-4)
    assert torch.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("tile_size", [8, 16])
def test_tiles_that_saturate_early_on_an_uneven_image(tile_size):
    """A 40x27 image, which neither tile size divides, under a scene where
    the left half saturates within its first few gaussians while each tile
    list is longer than a batch, and the right half never saturates.

    That covers the forward's tile-wide early exit (it must fire on the
    left, never on the right), its out-of-image threads (counted as done,
    so the bottom and right edge tiles can still exit) and the backward
    starting at the tile's deepest last contributor.
    """
    w, h = 40, 27
    g = torch.Generator().manual_seed(1)
    # 300 near, nearly opaque, wide gaussians over the left half...
    n_front, n_back = 300, 400
    front = torch.rand(n_front, 2, generator=g) * torch.tensor([18.0, 27.0])
    # ...and 400 faint ones behind, over the whole image.
    back = torch.rand(n_back, 2, generator=g) * torch.tensor([40.0, 27.0])
    means2d = torch.cat([front, back])
    depths = torch.cat(
        [torch.rand(n_front, generator=g) + 1.0, torch.rand(n_back, generator=g) + 3.0]
    )
    raw = torch.cat([torch.full((n_front,), 12.0), torch.full((n_back,), 6.0)])
    conics = torch.stack([1.0 / raw, torch.zeros(raw.shape[0]), 1.0 / raw], dim=-1)
    opacities = torch.cat(
        [torch.full((n_front,), 0.9), torch.rand(n_back, generator=g) * 0.02 + 0.005]
    )
    colors = torch.rand(n_front + n_back, 3, generator=g)
    radii = torch.full((n_front + n_back,), 12.0)
    valid = torch.ones(n_front + n_back)

    ref_inputs = [
        t.clone().requires_grad_() for t in (means2d, conics, opacities, colors)
    ]
    ref = rasterize_gaussians_ref(
        ref_inputs[0], depths, ref_inputs[1], ref_inputs[2], ref_inputs[3], valid, w, h
    )
    grad_out = torch.rand(*ref.shape, generator=g)
    (ref * grad_out).sum().backward()

    inputs = [
        t.to("mps").requires_grad_() for t in (means2d, conics, opacities, colors)
    ]
    image, _, final_T = rasterize_gaussians(
        inputs[0], depths.to("mps"), inputs[1], inputs[2], inputs[3],
        radii.to("mps"), valid.to("mps"), w, h, tile_size=tile_size, return_aux=True,
    )  # fmt: skip
    (image * grad_out.to("mps")).sum().backward()
    torch.mps.synchronize()

    # The scene does what the test needs: left saturated, right not.
    assert final_T[:, :12].max().item() < 1e-3
    assert final_T[:, 30:].min().item() > 0.5
    assert torch.allclose(image.cpu(), ref, atol=1e-4)
    for name, got, want in zip(
        ("means2d", "conics", "opacities", "colors"), inputs, ref_inputs
    ):
        assert torch.allclose(got.grad.cpu(), want.grad, atol=2e-3, rtol=2e-2), name


@pytest.mark.parametrize("tile_size", [4, 6, 16, 32])
def test_block_culling_keeps_every_contributing_gaussian(tile_size):
    """Thin splats at every angle and round sub-pixel ones, most missing most
    of a tile's 8x4 blocks: a block test that dropped one it should keep
    would change the image or lose gradient against the brute force.
    Tile sizes 4 and 6 leave SIMD groups partly filled.
    """
    w, h, n = 40, 27, 600
    g = torch.Generator().manual_seed(2)
    means2d = torch.rand(n, 2, generator=g) * torch.tensor([44.0, 31.0]) - 2.0
    depths = torch.rand(n, generator=g) * 5.0 + 1.0
    angle = torch.rand(n, generator=g) * math.pi
    long = torch.rand(n, generator=g) * 6.0 + 0.4
    thin = torch.full((n,), 0.4)
    c, s = angle.cos(), angle.sin()
    p, q = 1.0 / long**2, 1.0 / thin**2
    conics = torch.stack(
        [p * c * c + q * s * s, (p - q) * c * s, p * s * s + q * c * c], dim=-1
    )
    # Down to below the 1/255 cutoff; faint enough overall not to saturate.
    opacities = torch.rand(n, generator=g) ** 3 * 0.5 + 0.002
    colors = torch.rand(n, 3, generator=g)
    radii, valid = 3.0 * long, torch.ones(n)

    want = [t.clone().requires_grad_() for t in (means2d, conics, opacities, colors)]
    ref = rasterize_gaussians_ref(
        want[0], depths, want[1], want[2], want[3], valid, w, h
    )
    grad_out = torch.rand(*ref.shape, generator=g)
    (ref * grad_out).sum().backward()

    got = [t.to("mps").requires_grad_() for t in (means2d, conics, opacities, colors)]
    image = rasterize_gaussians(
        got[0], depths.to("mps"), got[1], got[2], got[3], radii.to("mps"),
        valid.to("mps"), w, h, tile_size=tile_size,
    )  # fmt: skip
    (image * grad_out.to("mps")).sum().backward()
    torch.mps.synchronize()

    assert torch.allclose(image.cpu(), ref, atol=1e-4)
    for name, a, b in zip(("means2d", "conics", "opacities", "colors"), got, want):
        assert torch.allclose(a.grad.cpu(), b.grad, atol=2e-3, rtol=2e-2), name


def test_a_tile_too_large_for_the_gpu_is_refused_clearly():
    from metalsplat.kernels import load_tile_kernel

    with pytest.raises(ValueError, match="tile_size=64 needs 4096 threads"):
        load_tile_kernel("rasterize", "rasterize_forward", 64)


def _brute_force_counts(means2d, depths, conics, opacities, valid, mask, w, h):
    """Per pixel, front to back: count the gaussians composited (alpha >=
    1/255, before the transmittance would fall below 1e-4)."""
    counts = torch.zeros(means2d.shape[0], dtype=torch.int64)
    order = torch.argsort(depths)
    for py in range(h):
        for px in range(w):
            if mask[py, px] == 0:
                continue
            T = 1.0
            for g in order.tolist():
                if valid[g] < 0.5:
                    continue
                dx = px + 0.5 - means2d[g, 0].item()
                dy = py + 0.5 - means2d[g, 1].item()
                a, b, c = conics[g].tolist()
                power = -0.5 * (a * dx * dx + 2 * b * dx * dy + c * dy * dy)
                if power > 0:
                    continue
                alpha = min(0.99, opacities[g].item() * math.exp(power))
                if alpha < 1.0 / 255.0:
                    continue
                if T * (1.0 - alpha) < 1e-4:
                    break
                counts[g] += 1
                T *= 1.0 - alpha
    return counts


def test_count_contributions_matches_brute_force():
    from metalsplat.ops.rasterize import count_contributions

    n, w, h = 60, 37, 29  # not tile multiples
    means2d, depths, conics, opacities, _, radii, valid = _random_scene(n)
    means2d = means2d * torch.tensor([w / W, h / H])
    opacities = opacities.clone()
    opacities[::3] = 0.99  # some pixels saturate before the end of the list
    valid = valid.clone()
    valid[5] = 0.0
    g = torch.Generator().manual_seed(4)
    mask = (torch.rand(h, w, generator=g) > 0.5).float()

    got = count_contributions(
        *(t.to("mps") for t in (means2d, depths, conics, opacities, radii, valid)),
        mask.to("mps"), w, h,
    ).cpu()  # fmt: skip
    want = _brute_force_counts(means2d, depths, conics, opacities, valid, mask, w, h)
    assert want.sum() > 100 and want[5] == 0
    assert torch.equal(got.long(), want)


def _wide_scene(n, w, h, seed):
    """Broad, faint gaussians: each covers most of the image, so it is
    composited by many pixels of every SIMD group and nothing saturates."""
    g = torch.Generator().manual_seed(seed)
    means2d = torch.rand(n, 2, generator=g) * torch.tensor([w, h])
    depths = torch.rand(n, generator=g) * 5.0 + 1.0
    s = torch.rand(n, 2, generator=g) * 6.0 + 4.0
    conics = torch.stack([1 / s[:, 0] ** 2, torch.zeros(n), 1 / s[:, 1] ** 2], dim=-1)
    opacities = torch.rand(n, generator=g) * 0.04 + 0.01
    colors = torch.rand(n, 3, generator=g)
    return means2d, depths, conics, opacities, colors, 4 * s.amax(-1), torch.ones(n)


def _mps_grads(scene, w, h, weight, tile_size):
    means2d, depths, conics, opacities, colors, radii, valid = (
        t.to("mps") for t in scene
    )
    leaves = [t.requires_grad_() for t in (means2d, conics, opacities, colors)]
    accum = torch.zeros(means2d.shape[0], device="mps")
    image = rasterize_gaussians(
        means2d, depths, conics, opacities, colors, radii, valid, w, h,
        tile_size=tile_size, abs_grad_accum=accum,
    )  # fmt: skip
    grads = torch.autograd.grad(image, leaves, weight.to("mps"))
    return [t.cpu() for t in (*grads, accum)]


@pytest.mark.parametrize("n", [47, 48, 49, 96, 97])
def test_backward_at_the_batch_boundaries_matches_reference(n):
    # A single 16x16 tile whose list straddles the backward's batches of 48.
    scene = _wide_scene(n, 16, 16, seed=n)
    weight = torch.randn(16, 16, 3, generator=torch.Generator().manual_seed(1))
    got = _mps_grads(scene, 16, 16, weight, tile_size=16)

    means2d, depths, conics, opacities, colors, _, valid = (t.double() for t in scene)
    leaves = [t.requires_grad_() for t in (means2d, conics, opacities, colors)]
    image = rasterize_gaussians_ref(
        means2d, depths, conics, opacities, colors, valid, 16, 16
    )
    want = torch.autograd.grad(image, leaves, weight.double())
    for g, w in zip(got, want):
        assert (w != 0).any(-1).all() if w.dim() == 2 else (w != 0).all()
        atol = 1e-4 * w.abs().max().item()
        torch.testing.assert_close(g.double(), w, rtol=0, atol=atol)


def test_backward_merged_and_unmerged_tiles_agree():
    # tile_size 32 has 32 SIMD groups, too many to merge in threadgroup
    # memory; every gradient, and the AbsGS signal, must agree with 16's.
    scene = _wide_scene(200, 70, 45, seed=3)
    weight = torch.randn(45, 70, 3, generator=torch.Generator().manual_seed(2))
    merged = _mps_grads(scene, 70, 45, weight, tile_size=16)
    unmerged = _mps_grads(scene, 70, 45, weight, tile_size=32)
    assert (merged[-1] > 0).all()
    for a, b in zip(merged, unmerged, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5 * b.abs().max().item())
