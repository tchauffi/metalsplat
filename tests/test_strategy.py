import math

import pytest
import torch

from metalsplat.gaussians import GaussianModel
from metalsplat.gaussians_2dgs import Gaussian2DModel
from metalsplat.optim import SparseAdam
from metalsplat.strategy import (
    DefaultStrategy,
    MCMCStrategy,
    Strategy,
    mcmc_noise_lr_for,
    relocation_opacity_and_scale,
)
from metalsplat.training import GaussianTrainingState


def _make_optimizer(m):
    return SparseAdam(
        [
            {"params": [m.means], "lr": 0.1},
            {"params": [m.raw_scales], "lr": 0.01},
            {"params": [m.raw_quats], "lr": 0.01},
            {"params": [m.raw_colors], "lr": 0.01},
            {"params": [m.raw_opacities], "lr": 0.01},
        ]
    )


def _stepped_state(opacities, model_cls=GaussianModel):
    n = opacities.shape[0]
    model = model_cls(torch.randn(n, 3), opacities=opacities)
    state = GaussianTrainingState(model, _make_optimizer)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    state.optimizer.step(torch.ones(n, dtype=torch.bool))
    return state


def _moments(state, param):
    return state.optimizer.state[param]["exp_avg"]


# --- relocation rule -------------------------------------------------------


def test_relocation_with_one_copy_is_the_identity():
    o = torch.tensor([0.1, 0.5, 0.97])
    s = torch.rand(3, 3) + 0.1
    new_o, new_s = relocation_opacity_and_scale(o, s, torch.ones(3, dtype=torch.long))
    torch.testing.assert_close(new_o, o)
    torch.testing.assert_close(new_s, s)


@pytest.mark.parametrize("n", [2, 5, 17, 51])
def test_relocated_copies_composite_to_the_original_opacity(n):
    o = torch.tensor([0.05, 0.3, 0.8, 0.99])
    new_o, _ = relocation_opacity_and_scale(
        o, torch.ones(4, 3), torch.full((4,), n, dtype=torch.long)
    )
    torch.testing.assert_close(1 - (1 - new_o) ** n, o, atol=1e-5, rtol=1e-5)


def test_relocation_scale_matches_the_papers_double_sum():
    # Eq. 9 of the MCMC paper, written out as the reference kernel does.
    o, n = 0.6, 7
    new_o = 1 - (1 - o) ** (1 / n)
    denom = sum(
        math.comb(i - 1, k) * (-1) ** k * new_o ** (k + 1) / math.sqrt(k + 1)
        for i in range(1, n + 1)
        for k in range(i)
    )
    _, new_s = relocation_opacity_and_scale(
        torch.tensor([o]), torch.ones(1, 3), torch.tensor([n])
    )
    torch.testing.assert_close(new_s, torch.full((1, 3), o / denom))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_relocation_on_mps_matches_cpu():
    # The rule runs in float64 on the CPU. Converting an MPS tensor with
    # .to("cpu", torch.float64) in one call silently returns zeros, which
    # made every relocated scale NaN; this guards the two-step transfer.
    o = torch.tensor([0.0051, 0.3, 0.9999]).repeat_interleave(51)
    n = torch.arange(1, 52).repeat(3)
    s = torch.rand(len(o), 3) + 0.1
    cpu_o, cpu_s = relocation_opacity_and_scale(o, s, n)
    mps_o, mps_s = relocation_opacity_and_scale(o.to("mps"), s.to("mps"), n.to("mps"))
    torch.testing.assert_close(mps_o.cpu(), cpu_o)
    torch.testing.assert_close(mps_s.cpu(), cpu_s)


def test_relocation_shrinks_scales_as_copies_grow():
    o = torch.full((4,), 0.7)
    _, s = relocation_opacity_and_scale(
        o, torch.ones(4, 3), torch.tensor([1, 2, 5, 20])
    )
    assert bool((s[1:, 0] < s[:-1, 0]).all())
    assert bool((s > 0).all())


# --- MCMC ------------------------------------------------------------------


def test_relocate_moves_dead_gaussians_onto_live_ones():
    torch.manual_seed(0)
    opacities = torch.tensor([0.9, 0.001, 0.6, 0.002, 0.8])
    state = _stepped_state(opacities)
    strategy = MCMCStrategy()

    moved = strategy.relocate(state)

    model = state.model
    assert moved == 2
    assert model.num_points == 5
    assert bool((model.opacities > strategy.min_opacity).all())
    live_means = model.means[torch.tensor([0, 2, 4])]
    for dead in (1, 3):
        # A relocated gaussian sits exactly on one of the live ones.
        assert bool((model.means[dead] == live_means).all(dim=1).any())


def test_relocate_conserves_opacity_of_shared_gaussians():
    torch.manual_seed(0)
    # One live gaussian: every dead one lands on it.
    opacities = torch.tensor([0.8, 0.001, 0.001, 0.001])
    state = _stepped_state(opacities)
    before = state.model.opacities[0].item()  # the warm-up step moved it

    MCMCStrategy().relocate(state)

    o = state.model.opacities.detach()
    torch.testing.assert_close(o, torch.full((4,), o[0].item()))
    torch.testing.assert_close(1 - (1 - o[0]) ** 4, torch.tensor(before))


def test_grow_adds_a_fraction_up_to_the_cap():
    torch.manual_seed(0)
    state = _stepped_state(torch.rand(40) * 0.9 + 0.05)
    strategy = MCMCStrategy(grow_rate=0.05, cap_max=43)

    assert strategy.grow(state) == 2  # int(1.05 * 40) - 40
    assert state.model.num_points == 42
    # New gaussians start cold; existing ones keep their moments unless drawn.
    assert torch.count_nonzero(_moments(state, state.model.means)[40:]) == 0
    assert strategy.grow(state) == 1  # capped at 43
    assert strategy.grow(state) == 0
    assert state.model.num_points == 43
    assert state.grad_accum.shape == (43,)


def test_noise_moves_only_near_transparent_gaussians():
    torch.manual_seed(0)
    model = GaussianModel(torch.zeros(2, 3), opacities=torch.tensor([0.001, 0.9]))
    MCMCStrategy(noise_lr=1e4).inject_noise(model, lr_means=1.0)
    assert model.means[0].abs().sum() > 0
    assert model.means[1].abs().sum() < 1e-6


def test_noise_handles_2dgs_scales():
    torch.manual_seed(0)
    model = Gaussian2DModel(torch.zeros(3, 3), opacities=torch.full((3,), 0.001))
    MCMCStrategy(noise_lr=1e4).inject_noise(model, lr_means=1.0)
    assert torch.isfinite(model.means).all()


def test_regularization_is_differentiable_and_weighted():
    model = GaussianModel(torch.zeros(4, 3), opacities=torch.full((4,), 0.5))
    reg = MCMCStrategy(opacity_reg=0.1, scale_reg=0.0).regularization(model)
    torch.testing.assert_close(reg, torch.tensor(0.05))
    reg.backward()
    assert model.raw_opacities.grad is not None


def test_mcmc_step_refines_only_inside_its_window():
    torch.manual_seed(0)
    state = _stepped_state(torch.full((20,), 0.5))
    strategy = MCMCStrategy(refine_start=100, refine_stop=300, refine_interval=100)
    assert strategy.step(state, 100, lr_means=1e-3) is None  # start is exclusive
    assert strategy.step(state, 200, lr_means=1e-3) == "mcmc: relocated 0, added 1"
    assert state.model.num_points == 21
    assert strategy.step(state, 300, lr_means=1e-3) is None  # stop is exclusive


def test_noise_lr_reproduces_the_reference_scale():
    extent = 4.0
    ref_lr = 1.6e-4 * extent
    assert mcmc_noise_lr_for(ref_lr, extent) == pytest.approx(5e5)
    assert mcmc_noise_lr_for(2 * ref_lr, extent) == pytest.approx(2.5e5)


# --- default (ADC) ---------------------------------------------------------


def test_default_strategy_calibrates_once_and_reports_it():
    torch.manual_seed(0)
    state = _stepped_state(torch.full((50,), 0.5))
    strategy = DefaultStrategy(split_scale=10.0, grad_threshold=None, max_points=None)
    state.grad_accum = torch.rand(50)
    state.grad_count = torch.ones(50)

    message = strategy.step(state, strategy.densify_start, lr_means=1e-3)

    assert strategy.grad_threshold is not None
    assert message == f"densify threshold fixed at {strategy.grad_threshold:.3e}"
    assert state.model.num_points > 50  # the top 10% cloned
    first = strategy.grad_threshold
    state.grad_accum = torch.rand(state.model.num_points) * 10
    state.grad_count = torch.ones(state.model.num_points)
    assert strategy.step(state, strategy.densify_start + 100, lr_means=1e-3) is None
    assert strategy.grad_threshold == first


def test_default_strategy_resets_opacity_on_schedule():
    state = _stepped_state(torch.full((10,), 0.5))
    strategy = DefaultStrategy(split_scale=10.0, densify_start=10**9)
    strategy.step(state, strategy.reset_interval, lr_means=1e-3)
    assert bool((state.model.opacities <= strategy.reset_value + 1e-6).all())


def test_base_strategy_changes_nothing():
    state = _stepped_state(torch.full((5,), 0.5))
    model = state.model
    strategy = Strategy()
    assert strategy.regularization(model) == 0.0
    assert strategy.step(state, 500, lr_means=1e-3) is None
    assert state.model is model
    assert not strategy.needs_grad_accum


def test_mcmc_updates_every_gaussian_by_default():
    visible = torch.tensor([True, False, False])
    assert bool(MCMCStrategy().optimizer_mask(visible).all())
    assert torch.equal(
        DefaultStrategy(split_scale=1.0).optimizer_mask(visible), visible
    )


# --- fused MCMC noise kernel -----------------------------------------------

mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)


def _noise_model(model_cls, n=4096, seed=0):
    g = torch.Generator().manual_seed(seed)
    axes = 2 if model_cls is Gaussian2DModel else 3
    model = model_cls(
        torch.randn(n, 3, generator=g),
        scales=torch.rand(n, axes, generator=g) * 0.2 + 0.01,
        quats=torch.randn(n, 4, generator=g),
        # Spans the gate: ~1 below opacity 0.005, ~0 above ~0.05.
        opacities=torch.rand(n, generator=g) * 0.06 + 1e-4,
    )
    # Unnormalised quaternions, as training leaves them.
    model.raw_quats.data *= torch.rand(n, 1, generator=g) * 3 + 0.2
    return model


@mps
@pytest.mark.parametrize("model_cls", [GaussianModel, Gaussian2DModel])
def test_fused_noise_matches_the_pytorch_formula(model_cls):
    from metalsplat.strategy import perturb_positions, perturb_positions_torch

    cpu = _noise_model(model_cls)
    gpu = _noise_model(model_cls).to("mps")
    noise = torch.randn(cpu.num_points, 3, generator=torch.Generator().manual_seed(1))
    before = cpu.means.detach().clone()

    perturb_positions_torch(cpu, 2.5, noise)
    perturb_positions(gpu, 2.5, noise.to("mps"))

    moved_cpu = cpu.means.detach() - before
    moved_gpu = gpu.means.detach().cpu() - before
    assert moved_cpu.abs().max() > 1e-3  # the test exercises real moves
    torch.testing.assert_close(moved_gpu, moved_cpu, rtol=1e-4, atol=1e-6)


@mps
def test_fused_noise_has_the_right_distribution():
    from metalsplat.strategy import perturb_positions

    n, s = 200_000, torch.tensor([0.5, 1.0, 2.0])
    model = GaussianModel(
        torch.zeros(n, 3),
        scales=s.expand(n, 3).clone(),
        opacities=torch.full((n,), 1e-4),
    ).to("mps")
    # The gate peaks at sigmoid(0.5) ~= 0.62, at opacity 0.
    gate = torch.sigmoid(torch.tensor(100.0 * ((1.0 - 1e-4) - 0.995)))
    torch.manual_seed(0)
    perturb_positions(model, 0.1)
    d = model.means.detach().cpu()
    # Identity rotation: displacement = s^2 x gate x 0.1 x N(0, 1), per axis.
    expected_std = s**2 * gate * 0.1
    torch.testing.assert_close(d.std(dim=0), expected_std, rtol=0.01, atol=0)
    assert bool((d.mean(dim=0).abs() < 4 * expected_std / n**0.5).all())
    corr = torch.corrcoef(d.T)
    assert bool((corr - torch.eye(3)).abs().max() < 0.01)  # independent axes


@mps
def test_fused_noise_follows_torch_manual_seed():
    from metalsplat.strategy import perturb_positions

    def run(seed):
        model = _noise_model(GaussianModel).to("mps")
        torch.manual_seed(seed)
        perturb_positions(model, 1.0)
        return model.means.detach().cpu()

    assert torch.equal(run(3), run(3))
    assert not torch.equal(run(3), run(4))
