"""The Metal tile-binning kernels against the pure-PyTorch reference.

The two must agree *exactly*, not approximately: these outputs are indices
and ranges, so a single element out of place silently composites the wrong
gaussians into a tile.
"""

import pytest
import torch

from metalsplat.ops.tiling import bin_and_sort_gaussians, bin_and_sort_rects
from metalsplat.reference.tiling_ref import bin_and_sort_gaussians as bin_ref
from metalsplat.reference.tiling_ref import bin_and_sort_rects as rects_ref
from metalsplat.reference.tiling_ref import ellipse_rects, sigma_extent

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)

W, H = 200, 130  # deliberately not a multiple of the tile size


def _isotropic_conic(radii: torch.Tensor) -> torch.Tensor:
    """Conic for a circular gaussian whose 3-sigma extent equals `radii`.

    The binner derives its per-axis half-extents from the conic, so tests
    that specify a radius need a conic that agrees with it: sigma = r/3, and
    the conic is the inverse covariance, diag(1/sigma^2).
    """
    sigma = (radii / 3.0).clamp_min(1e-6)
    inv_var = 1.0 / (sigma * sigma)
    return torch.stack([inv_var, torch.zeros_like(inv_var), inv_var], dim=-1)


def _scene(n, seed=0, max_radius=30.0):
    g = torch.Generator().manual_seed(seed)
    # Spread centres beyond the image on both sides so off-screen culling,
    # partial overlap and full coverage are all exercised.
    means2d = torch.rand(n, 2, generator=g) * torch.tensor(
        [W * 1.6, H * 1.6]
    ) - torch.tensor([W * 0.3, H * 0.3])
    depths = torch.rand(n, generator=g) * 10.0 + 0.5
    radii = (torch.rand(n, generator=g) * max_radius).floor()
    valid = (torch.rand(n, generator=g) > 0.2).float()
    return means2d, depths, radii, valid


def _compare(means2d, depths, radii, valid, tile_size=16):
    conics = _isotropic_conic(radii)
    ref = bin_ref(means2d, depths, conics, radii, valid, W, H, tile_size)
    got = bin_and_sort_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        tile_size,
    )
    torch.mps.synchronize()

    assert got.tiles_x == ref.tiles_x and got.tiles_y == ref.tiles_y
    assert got.sorted_gaussian_ids.shape == ref.sorted_gaussian_ids.shape
    assert torch.equal(got.sorted_gaussian_ids.cpu(), ref.sorted_gaussian_ids)
    assert torch.equal(got.tile_bins.cpu(), ref.tile_bins)
    return ref


@pytest.mark.parametrize("n", [1, 17, 500, 5000])
def test_matches_reference(n):
    ref = _compare(*_scene(n, seed=n))
    # n=1 may legitimately cull its only gaussian; the larger cases must not
    # be silently comparing two empty results.
    if n > 1:
        assert ref.sorted_gaussian_ids.numel() > 0


@pytest.mark.parametrize("tile_size", [8, 16, 32])
def test_matches_reference_across_tile_sizes(tile_size):
    _compare(*_scene(800, seed=7), tile_size=tile_size)


def test_matches_reference_with_large_radii():
    # Radii big enough that single gaussians blanket most of the tile grid,
    # which is where the per-gaussian write loop does the most work.
    _compare(*_scene(200, seed=3, max_radius=180.0))


def test_all_invalid_returns_empty():
    means2d, depths, radii, _ = _scene(64, seed=11)
    valid = torch.zeros(64)
    ref = _compare(means2d, depths, radii, valid)
    assert ref.sorted_gaussian_ids.numel() == 0


def test_zero_radius_gaussians_are_culled():
    means2d, depths, _, valid = _scene(64, seed=12)
    radii = torch.zeros(64)
    ref = _compare(means2d, depths, radii, valid)
    assert ref.sorted_gaussian_ids.numel() == 0


def test_fully_offscreen_gaussians_are_culled():
    # Centres far off the left/top with radii too small to reach the image.
    means2d = torch.tensor([[-500.0, -500.0], [W + 500.0, H + 500.0]])
    depths = torch.tensor([1.0, 2.0])
    radii = torch.tensor([4.0, 4.0])
    valid = torch.ones(2)
    ref = _compare(means2d, depths, radii, valid)
    assert ref.sorted_gaussian_ids.numel() == 0


def test_depth_order_within_a_tile_is_front_to_back():
    # Three gaussians on the same tile, deliberately supplied back-to-front.
    means2d = torch.tensor([[8.0, 8.0], [8.0, 8.0], [8.0, 8.0]])
    depths = torch.tensor([5.0, 1.0, 3.0])
    radii = torch.tensor([2.0, 2.0, 2.0])
    valid = torch.ones(3)

    got = bin_and_sort_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        _isotropic_conic(radii).to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
    )
    torch.mps.synchronize()
    start, end = got.tile_bins[0].tolist()
    assert got.sorted_gaussian_ids[start:end].cpu().tolist() == [1, 2, 0]


def test_empty_input():
    got = bin_and_sort_gaussians(
        torch.empty(0, 2, device="mps"),
        torch.empty(0, device="mps"),
        torch.empty(0, 3, device="mps"),
        torch.empty(0, device="mps"),
        torch.empty(0, device="mps"),
        W,
        H,
    )
    assert got.sorted_gaussian_ids.numel() == 0
    assert got.tile_bins.shape == (got.tiles_x * got.tiles_y, 2)
    assert int(got.tile_bins.sum()) == 0


def _anisotropic_scene(n, seed=0):
    """Elongated, arbitrarily-oriented gaussians -- the case the tight box exists for."""
    g = torch.Generator().manual_seed(seed)
    means2d = torch.rand(n, 2, generator=g) * torch.tensor(
        [W * 1.2, H * 1.2]
    ) - torch.tensor([W * 0.1, H * 0.1])
    depths = torch.rand(n, generator=g) * 10.0 + 0.5
    # Random covariance: rotate a strongly anisotropic diagonal.
    sx = torch.rand(n, generator=g) * 20.0 + 1.0
    sy = torch.rand(n, generator=g) * 2.0 + 0.5
    theta = torch.rand(n, generator=g) * 3.14159
    ct, st = theta.cos(), theta.sin()
    vxx = ct * ct * sx**2 + st * st * sy**2
    vyy = st * st * sx**2 + ct * ct * sy**2
    vxy = ct * st * (sx**2 - sy**2)
    det = vxx * vyy - vxy * vxy
    conics = torch.stack(
        [vyy / det, -vxy / det, vxx / det], dim=-1
    )  # inverse covariance
    lam = 0.5 * (vxx + vyy) + (((vxx - vyy) * 0.5) ** 2 + vxy**2).sqrt()
    radii = torch.ceil(3.0 * lam.sqrt())  # circumscribed circle, as project computes it
    valid = torch.ones(n)
    return means2d, depths, conics, radii, valid


def test_anisotropic_gaussians_match_the_reference():
    means2d, depths, conics, radii, valid = _anisotropic_scene(400, seed=5)
    ref = bin_ref(means2d, depths, conics, radii, valid, W, H, 16)
    got = bin_and_sort_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        16,
    )
    torch.mps.synchronize()

    assert ref.sorted_gaussian_ids.numel() > 0
    assert torch.equal(got.sorted_gaussian_ids.cpu(), ref.sorted_gaussian_ids)
    assert torch.equal(got.tile_bins.cpu(), ref.tile_bins)


def test_tight_box_emits_fewer_pairs_than_the_circumscribed_circle():
    # The whole point of binning from the conic rather than a radius: a long
    # thin splat should not claim a square region as wide as it is long.
    means2d, depths, conics, radii, valid = _anisotropic_scene(400, seed=6)

    tight = bin_ref(means2d, depths, conics, radii, valid, W, H, 16)
    # An isotropic conic of the same 3-sigma radius reproduces the old
    # circumscribed-circle behaviour exactly.
    loose = bin_ref(means2d, depths, _isotropic_conic(radii), radii, valid, W, H, 16)

    assert tight.sorted_gaussian_ids.numel() < loose.sorted_gaussian_ids.numel()
    ratio = tight.sorted_gaussian_ids.numel() / loose.sorted_gaussian_ids.numel()
    assert ratio < 0.9, f"tight box saved only {100 * (1 - ratio):.1f}%"


def _pairs(res):
    """The binning as a set of (gaussian, tile)."""
    lengths = (res.tile_bins[:, 1] - res.tile_bins[:, 0]).cpu().long()
    tiles = torch.repeat_interleave(torch.arange(lengths.numel()), lengths)
    return set(zip(res.sorted_gaussian_ids.cpu().tolist(), tiles.tolist(), strict=True))


def _pairs_by_pixel(means2d, conics, extent, tile_size=16):
    """Every (gaussian, tile) with a pixel centre inside the ellipse, by
    testing every pixel in float64."""
    y, x = torch.meshgrid(
        torch.arange(H, dtype=torch.float64) + 0.5,
        torch.arange(W, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    tiles_x = (W + tile_size - 1) // tile_size
    tile = (y // tile_size * tiles_x + x // tile_size).long()
    out = set()
    for g, ((mx, my), (a, b, c), k) in enumerate(
        zip(means2d.tolist(), conics.tolist(), extent.tolist(), strict=True)
    ):
        dx, dy = x - mx, y - my
        inside = a * dx * dx + 2 * b * dx * dy + c * dy * dy <= k * k
        out |= {(g, t) for t in tile[inside].unique().tolist()}
    return out


def _bin_mps(means2d, depths, conics, radii, valid, opacities):
    args = (t.to("mps") for t in (means2d, depths, conics, radii, valid))
    return bin_and_sort_gaussians(*args, W, H, 16, opacities=opacities.to("mps"))


def _thin_scene(n, seed):
    """Aspect ratios up to ~1000, on both sides of the singular fallback."""
    g = torch.Generator().manual_seed(seed)
    means2d = torch.rand(n, 2, generator=g) * torch.tensor([W * 1.4, H * 1.4])
    means2d = means2d - torch.tensor([W * 0.2, H * 0.2])
    s_long = 10.0 ** (torch.rand(n, generator=g) * 2.5)
    s_short = 0.3 + torch.rand(n, generator=g)
    theta = torch.rand(n, generator=g) * 3.14159
    ct, st = theta.cos(), theta.sin()
    p, q = 1.0 / s_long**2, 1.0 / s_short**2
    conics = torch.stack(
        [ct * ct * p + st * st * q, ct * st * (p - q), st * st * p + ct * ct * q], -1
    )
    depths = torch.rand(n, generator=g) * 10.0 + 0.5
    return means2d, depths, conics, torch.ceil(3.0 * s_long), torch.ones(n)


@pytest.mark.parametrize("scene", [_anisotropic_scene, _thin_scene])
def test_exact_overlap_covers_every_pixel_and_little_else(scene):
    means2d, depths, conics, radii, valid = scene(300, seed=21)
    opacities = torch.rand(300, generator=torch.Generator().manual_seed(22))
    extent = sigma_extent(opacities, 300, "cpu")

    got = _pairs(_bin_mps(means2d, depths, conics, radii, valid, opacities))
    needed = _pairs_by_pixel(means2d, conics, extent)
    assert needed <= got  # nothing the rasterizer composites is dropped

    rects = ellipse_rects(means2d, conics, radii, valid, extent)
    boxed = _pairs(rects_ref(rects, depths, valid, W, H, 16))
    assert got <= boxed
    # Of the rectangle's tiles that hold no pixel, most are gone. Not all:
    # an ellipse thinner than a pixel crosses tiles between pixel centres.
    assert len(got - needed) < 0.5 * len(boxed - needed)


def test_thin_scene_matches_the_reference():
    args = _thin_scene(400, seed=23)
    a, b, c = args[2].unbind(-1)
    singular = (a * c - b * b) <= 1e-4 * a * c
    assert 0 < singular.sum() < 400  # both branches are exercised
    opacities = torch.rand(400, generator=torch.Generator().manual_seed(24))
    ref = bin_ref(*args, W, H, 16, opacities)
    got = _bin_mps(*args, opacities)
    assert torch.equal(got.sorted_gaussian_ids.cpu(), ref.sorted_gaussian_ids)
    assert torch.equal(got.tile_bins.cpu(), ref.tile_bins)


@pytest.mark.parametrize("scene", [_anisotropic_scene, _thin_scene])
def test_exact_overlap_renders_identically_to_the_rectangles(scene, monkeypatch):
    from metalsplat.ops import rasterize

    n = 1500
    means2d, depths, conics, radii, valid = (t.to("mps") for t in scene(n, seed=25))
    g = torch.Generator().manual_seed(26)
    opacities = (torch.rand(n, generator=g) * 0.6).to("mps")
    colors = torch.rand(n, 3, generator=g).to("mps")
    n_pairs = []

    def by_rectangle(means2d, depths, conics, radii, valid, w, h, ts, opacities):
        extent = sigma_extent(opacities, n, "mps")
        rects = ellipse_rects(means2d, conics, radii, valid, extent)
        res = bin_and_sort_rects(rects, depths, valid, w, h, ts)
        n_pairs.append(res.sorted_gaussian_ids.numel())
        return res

    def render():
        return rasterize.rasterize_gaussians(
            means2d, depths, conics, opacities, colors, radii, valid, W, H,
            return_aux=True,
        )  # fmt: skip

    exact = render()
    monkeypatch.setattr(rasterize, "bin_and_sort_gaussians", by_rectangle)
    boxed = render()
    assert exact[0].max() > 0.1
    for e, b in zip(exact, boxed, strict=True):
        assert torch.equal(e, b)
    exact_bins = bin_and_sort_gaussians(
        means2d, depths, conics, radii, valid, W, H, opacities=opacities
    )
    assert exact_bins.sorted_gaussian_ids.numel() < n_pairs[0]


def test_opacity_aware_extent_matches_reference():
    means2d, depths, radii, valid = _scene(2000, seed=11)
    g = torch.Generator().manual_seed(12)
    # Includes opacities below 1/255, which must be culled outright.
    opacities = torch.rand(means2d.shape[0], generator=g) ** 3
    conics = _isotropic_conic(radii)

    ref = bin_ref(means2d, depths, conics, radii, valid, W, H, 16, opacities)
    got = bin_and_sort_gaussians(
        means2d.to("mps"),
        depths.to("mps"),
        conics.to("mps"),
        radii.to("mps"),
        valid.to("mps"),
        W,
        H,
        16,
        opacities=opacities.to("mps"),
    )
    torch.mps.synchronize()

    assert ref.sorted_gaussian_ids.numel() > 0
    assert torch.equal(got.sorted_gaussian_ids.cpu(), ref.sorted_gaussian_ids)
    assert torch.equal(got.tile_bins.cpu(), ref.tile_bins)
    faint = (opacities <= 1.0 / 255.0).nonzero().flatten()
    assert faint.numel() > 0
    assert not torch.isin(ref.sorted_gaussian_ids, faint.to(torch.int32)).any()


@pytest.mark.parametrize("tiles", [[0], [40], [116], [3, 4, 50], [0, 60, 116]])
def test_empty_tiles_get_empty_ranges(tiles):
    # One small gaussian in each listed tile of the 13x9 grid; every other
    # tile -- before, between and after them -- must come out empty.
    t = torch.tensor(tiles)
    means2d = torch.stack([t % 13, t // 13], dim=-1) * 16.0 + 1.5
    n = len(tiles)
    radii, valid = torch.full((n,), 1.0), torch.ones(n)
    ref = _compare(means2d, torch.arange(n) + 1.0, radii, valid)
    lengths = ref.tile_bins[:, 1] - ref.tile_bins[:, 0]
    assert lengths.nonzero().flatten().tolist() == tiles
