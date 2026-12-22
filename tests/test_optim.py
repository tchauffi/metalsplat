"""Adam state surviving a change in gaussian count, and SparseAdam."""

import pytest
import torch

from metalsplat.densify import densify_and_prune, prune_low_opacity
from metalsplat.gaussians import GaussianModel
from metalsplat.optim import (
    NEW_GAUSSIAN,
    SparseAdam,
    migrate_optimizer_state,
    sh_lr_scale,
)


def _model(n=10):
    # Non-zero means on purpose: the loss below is quadratic, so means
    # sitting exactly at the origin would get zero gradient and Adam would
    # accumulate nothing, making these tests pass on empty state.
    torch.manual_seed(n)
    return GaussianModel(
        torch.randn(n, 3),
        scales=torch.full((n, 3), 0.5),
        opacities=torch.full((n,), 0.5),
        colors=torch.rand(n, 3),
    )


def _optimizer(m):
    return torch.optim.Adam(
        [
            {"params": [m.means], "lr": 1e-3},
            {"params": [m.raw_scales, m.raw_quats, m.raw_colors], "lr": 1e-2},
            {"params": [m.raw_opacities], "lr": 5e-2},
        ]
    )


def _take_steps(model, opt, steps=5):
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = (
            model.means.pow(2).sum()
            + model.raw_scales.pow(2).sum()
            + model.raw_quats.pow(2).sum()
            + model.raw_colors.pow(2).sum()
            + model.raw_opacities.pow(2).sum()
        )
        loss.backward()
        opt.step()


def test_moments_are_carried_across_a_prune():
    model = _model(10)
    opt = _optimizer(model)
    _take_steps(model, opt)
    before = opt.state[model.means]["exp_avg"].clone()
    assert before.abs().sum() > 0  # Adam actually accumulated something

    with torch.no_grad():
        model.raw_opacities[3] = -10.0
    pruned, n_pruned, source_index = prune_low_opacity(model)
    assert n_pruned == 1

    new_opt = migrate_optimizer_state(opt, _optimizer(pruned), source_index)
    after = new_opt.state[pruned.means]["exp_avg"]

    keep = [i for i in range(10) if i != 3]
    assert torch.allclose(after, before[keep])


def test_new_gaussians_start_from_zero_state():
    model = _model(6)
    opt = _optimizer(model)
    _take_steps(model, opt)

    # Two survivors, one brand-new gaussian.
    source_index = torch.tensor([0, 2, NEW_GAUSSIAN])
    grown = _model(3)
    new_opt = migrate_optimizer_state(opt, _optimizer(grown), source_index)

    before = opt.state[model.means]["exp_avg"]
    after = new_opt.state[grown.means]["exp_avg"]
    assert torch.allclose(after[0], before[0])
    assert torch.allclose(after[1], before[2])
    assert torch.equal(after[2], torch.zeros(3))


def test_step_count_is_preserved():
    # Resetting `step` restarts Adam's bias correction, which inflates the
    # effective step size right after every densification.
    model = _model(4)
    opt = _optimizer(model)
    _take_steps(model, opt, steps=7)
    step_before = opt.state[model.means]["step"]

    new_opt = migrate_optimizer_state(opt, _optimizer(model), torch.arange(4))
    step_after = new_opt.state[model.means]["step"]

    assert float(step_after) == float(step_before) > 0


def test_every_parameter_group_is_migrated():
    model = _model(8)
    opt = _optimizer(model)
    _take_steps(model, opt)

    source_index = torch.arange(8)
    new_opt = migrate_optimizer_state(opt, _optimizer(model), source_index)

    for param in (
        model.means,
        model.raw_scales,
        model.raw_quats,
        model.raw_colors,
        model.raw_opacities,
    ):
        old_state = opt.state[param]
        new_state = new_opt.state[param]
        assert torch.allclose(new_state["exp_avg"], old_state["exp_avg"])
        assert torch.allclose(new_state["exp_avg_sq"], old_state["exp_avg_sq"])


def test_densify_source_index_maps_survivors_correctly():
    n = 10
    model = _model(n)
    opt = _optimizer(model)
    _take_steps(model, opt)
    with torch.no_grad():
        model.raw_scales[0] = torch.log(torch.tensor(2.0))  # split candidate

    grad_count = torch.ones(n)
    grad_accum = torch.full((n,), 1.0)
    grad_accum[0] = 10.0
    grad_accum[1] = 9.0
    densified, stats = densify_and_prune(
        model, grad_accum, grad_count, scene_scale=1.0, grad_percentile=0.8
    )

    assert stats.source_index.shape[0] == densified.num_points
    # Survivors point at real old rows; split children and clones are new.
    assert (
        int((stats.source_index == NEW_GAUSSIAN).sum())
        == 2 * stats.n_split + stats.n_cloned
    )
    existing = stats.source_index[stats.source_index >= 0]
    assert existing.max() < n
    assert existing.unique().numel() == existing.numel()  # no old gaussian reused twice

    new_opt = migrate_optimizer_state(opt, _optimizer(densified), stats.source_index)
    before = opt.state[model.means]["exp_avg"]
    after = new_opt.state[densified.means]["exp_avg"]
    assert torch.allclose(after[: existing.numel()], before[existing])
    assert after[existing.numel() :].abs().sum() == 0


def test_a_no_op_prune_still_yields_a_usable_identity_mapping():
    model = _model(5)
    opt = _optimizer(model)
    _take_steps(model, opt)

    same, n_pruned, source_index = prune_low_opacity(model)
    assert n_pruned == 0 and same is model
    assert torch.equal(source_index, torch.arange(5))

    new_opt = migrate_optimizer_state(opt, _optimizer(model), source_index)
    assert torch.allclose(
        new_opt.state[model.means]["exp_avg"], opt.state[model.means]["exp_avg"]
    )


def _sparse_optimizer(m):
    return SparseAdam(
        [
            {"params": [m.means], "lr": 1e-3},
            {"params": [m.raw_scales, m.raw_quats, m.raw_colors], "lr": 1e-2},
            {"params": [m.raw_opacities], "lr": 5e-2},
        ]
    )


def test_sparse_adam_matches_dense_adam_when_everything_is_visible():
    # With every row visible, SparseAdam's update is exactly dense Adam's --
    # this pins down the per-row math independent of the sparsity behavior.
    torch.manual_seed(0)
    dense_param = torch.randn(6, 3, requires_grad=True)
    sparse_param = dense_param.detach().clone().requires_grad_(True)

    dense_opt = torch.optim.Adam([dense_param], lr=1e-2)
    sparse_opt = SparseAdam([sparse_param], lr=1e-2)
    visible = torch.ones(6, dtype=torch.bool)

    for _ in range(5):
        dense_opt.zero_grad()
        sparse_opt.zero_grad()
        dense_param.pow(2).sum().backward()
        sparse_param.pow(2).sum().backward()
        dense_opt.step()
        sparse_opt.step(visible)

    assert torch.allclose(dense_param, sparse_param, atol=1e-6)


def test_sparse_adam_leaves_invisible_rows_completely_untouched():
    model = _model(6)
    opt = _sparse_optimizer(model)

    visible = torch.tensor([True, False, True, False, True, False])
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = model.means.pow(2).sum() + model.raw_opacities.pow(2).sum()
        loss.backward()
        before = model.means.detach().clone()
        opt.step(visible)

        assert torch.equal(model.means[~visible], before[~visible])
        assert torch.equal(
            opt.state[model.means]["exp_avg"][~visible],
            torch.zeros_like(before[~visible]),
        )
    assert model.means[visible].detach().ne(before[visible]).any()


def test_sparse_adam_step_counter_advances_even_when_nothing_is_visible():
    # Bias correction should track elapsed training steps, not how many
    # times a row happened to be visible -- otherwise a gaussian that
    # reappears after a long absence would get an inflated effective LR.
    model = _model(4)
    opt = _sparse_optimizer(model)
    never_visible = torch.zeros(4, dtype=torch.bool)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        model.means.pow(2).sum().backward()
        opt.step(never_visible)

    assert float(opt.state[model.means]["step"]) == 3.0


def test_sparse_adam_state_migrates_like_dense_adam():
    model = _model(10)
    opt = _sparse_optimizer(model)
    visible = torch.ones(10, dtype=torch.bool)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = (
            model.means.pow(2).sum()
            + model.raw_scales.pow(2).sum()
            + model.raw_quats.pow(2).sum()
            + model.raw_colors.pow(2).sum()
            + model.raw_opacities.pow(2).sum()
        )
        loss.backward()
        opt.step(visible)
    before = opt.state[model.means]["exp_avg"].clone()
    assert before.abs().sum() > 0

    with torch.no_grad():
        model.raw_opacities[3] = -10.0
    pruned, n_pruned, source_index = prune_low_opacity(model)
    assert n_pruned == 1

    new_opt = migrate_optimizer_state(opt, _sparse_optimizer(pruned), source_index)
    after = new_opt.state[pruned.means]["exp_avg"]

    keep = [i for i in range(10) if i != 3]
    assert torch.allclose(after, before[keep])


def test_sparse_adam_lr_scale_scales_the_update_per_coefficient():
    from metalsplat.optim import sh_lr_scale

    sh = torch.nn.Parameter(torch.zeros(3, 4, 3))
    scale = sh_lr_scale(sh)
    assert torch.allclose(scale.squeeze(-1), torch.tensor([1.0, 0.05, 0.05, 0.05]))

    opt = SparseAdam([{"params": [sh], "lr": 0.1, "lr_scale": scale}])
    sh.grad = torch.ones_like(sh)
    opt.step(torch.ones(3, dtype=torch.bool))

    # First Adam step moves every element by ~lr, times its scale.
    assert torch.allclose(sh[:, 0], torch.full((3, 3), -0.1), atol=1e-6)
    assert torch.allclose(sh[:, 1:], torch.full((3, 3, 3), -0.005), atol=1e-6)


mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)
SH_DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def _run_sh(interval, device="cpu", steps=12, fused=True, grads=None):
    """SparseAdam over one (N, 16, 3) SH parameter; yields it after each step."""
    g = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.randn(50, 16, 3, generator=g).to(device))
    opt = SparseAdam(
        [{"params": [p], "lr": 0.01, "lr_scale": sh_lr_scale(p),
          "rest_interval": interval}],
        fused=fused,
    )  # fmt: skip
    history = [p.detach().cpu().clone()]
    for _ in range(steps):
        p.grad = torch.randn(50, 16, 3, generator=g).to(device)
        visible = torch.rand(50, generator=g) > 0.3
        opt.step(visible.to(device))
        history.append(p.detach().cpu().clone())
    return history


@pytest.mark.parametrize("device", SH_DEVICES)
def test_rest_interval_updates_dc_every_step_and_the_rest_every_nth(device):
    every, fourth = _run_sh(1, device), _run_sh(4, device)
    for step in range(1, 13):
        # DC is untouched by the interval.
        assert torch.equal(fourth[step][:, 0], every[step][:, 0])
        moved = not torch.equal(fourth[step][:, 1:], fourth[step - 1][:, 1:])
        assert moved == (step % 4 == 0)


@pytest.mark.parametrize("device", SH_DEVICES)
def test_rest_interval_is_adam_on_the_steps_it_keeps(device):
    # The rest bands must follow plain Adam run on every 3rd gradient at 3x
    # the rate, with bias correction counting those updates only.
    got = _run_sh(3, device, steps=12)[-1][:, 1:]
    g = torch.Generator().manual_seed(0)
    p = torch.nn.Parameter(torch.randn(50, 16, 3, generator=g))
    q = torch.nn.Parameter(p.detach()[:, 1:].clone())
    opt = SparseAdam([q], lr=0.01 / 20 * 3)
    for step in range(1, 13):
        grad, visible = torch.randn(50, 16, 3, generator=g), torch.rand(50, generator=g)
        if step % 3 == 0:
            q.grad = grad[:, 1:]
            opt.step(visible > 0.3)
    torch.testing.assert_close(got, q.detach(), rtol=1e-5, atol=1e-6)


@mps
def test_rest_interval_fused_matches_torch():
    for a, b in zip(_run_sh(4, "mps"), _run_sh(4, "mps", fused=False), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_updates_rest_follows_the_schedule_across_densification():
    p = torch.nn.Parameter(torch.zeros(5, 4, 3))

    def make(q):
        return SparseAdam([{"params": [q], "lr": 0.01, "rest_interval": 3}])

    opt, due = make(p), []
    for step in range(1, 10):
        due.append(opt.updates_rest())
        p.grad = torch.ones_like(p)
        opt.step(torch.ones(5, dtype=torch.bool))
        if step == 4:  # a densify round rebuilds the optimizer mid-interval
            q = torch.nn.Parameter(p.detach().clone())
            opt, p = migrate_optimizer_state(opt, make(q), torch.arange(5)), q
    assert due == [False, False, True] * 3
    assert SparseAdam([torch.nn.Parameter(torch.zeros(5, 4, 3))]).updates_rest()


def test_rest_interval_must_be_positive():
    p = torch.nn.Parameter(torch.zeros(5, 4, 3))
    with pytest.raises(ValueError, match="rest_interval"):
        SparseAdam([{"params": [p], "rest_interval": 0}]).updates_rest()
