import pytest
import torch

from metalsplat.gaussians import GaussianModel
from metalsplat.gaussians_2dgs import Gaussian2DModel
from metalsplat.optim import NEW_GAUSSIAN, SparseAdam
from metalsplat.training import (
    GaussianTrainingState,
    estimate_scene_scale,
    morton_order,
)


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


def _stepped_state(model_cls=GaussianModel, n=5, **kwargs):
    model = model_cls(torch.randn(n, 3))
    state = GaussianTrainingState(model, _make_optimizer, **kwargs)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    state.optimizer.step(torch.ones(n, dtype=torch.bool))
    return state


@pytest.mark.parametrize("model_cls", [GaussianModel, Gaussian2DModel])
def test_replace_model_carries_everything_per_gaussian(model_cls):
    state = _stepped_state(model_cls, filter_3d=torch.arange(5.0))
    state.optimizer.param_groups[0]["lr"] = 0.0123  # e.g. a scheduled means rate
    old_model, old_optimizer = state.model, state.optimizer

    source = torch.tensor([4, 1, NEW_GAUSSIAN])
    parent = torch.tensor([4, 1, 1])
    new_model = old_model.select(torch.tensor([4, 1, 1]))
    state.replace_model(new_model, source, parent)

    assert state.model is new_model
    assert state.optimizer.param_groups[0]["lr"] == 0.0123
    old_avg = old_optimizer.state[old_model.means]["exp_avg"]
    new_avg = state.optimizer.state[new_model.means]["exp_avg"]
    assert torch.equal(new_avg[:2], old_avg[torch.tensor([4, 1])])
    assert torch.count_nonzero(new_avg[2]) == 0  # a new gaussian starts cold
    assert torch.equal(state.filter_3d, torch.tensor([4.0, 1.0, 1.0]))
    assert state.grad_accum.shape == state.grad_count.shape == (3,)


def test_replacing_with_the_same_model_keeps_state():
    state = _stepped_state()
    state.record_visibility(torch.tensor([True, False, True, False, False]))
    optimizer = state.optimizer

    state.replace_model(state.model, torch.arange(5))

    assert state.optimizer is optimizer
    assert torch.equal(state.grad_count, torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0]))


def test_pixel_count_only_when_tracked():
    assert _stepped_state().pixel_count is None
    tracked = _stepped_state(Gaussian2DModel, track_pixel_count=True)
    assert tracked.pixel_count.shape == (5,)


def test_estimate_scene_scale_is_the_nearest_neighbour_spacing():
    grid = torch.stack(
        torch.meshgrid(*[torch.arange(6.0)] * 3, indexing="ij"), dim=-1
    ).reshape(-1, 3)
    assert estimate_scene_scale(grid * 0.25) == pytest.approx(0.25)


def test_record_visibility_counts_steps_seen():
    state = _stepped_state()
    state.record_visibility(torch.tensor([True, False, True, False, False]))
    state.record_visibility(torch.tensor([True, True, False, False, False]))
    assert state.grad_count.tolist() == [2.0, 1.0, 1.0, 0.0, 0.0]


def test_morton_order_visits_every_octant_in_turn():
    g = torch.Generator().manual_seed(0)
    points = torch.rand(4000, 3, generator=g)
    points[0] = torch.tensor([1e6, -1e6, 0.0])  # must not flatten the rest
    order = morton_order(points)
    assert torch.equal(order.sort().values, torch.arange(4000))
    # Consecutive points are far closer together than in random order.
    p = points[order][(order != 0)]
    ordered = (p[1:] - p[:-1]).norm(dim=-1).mean()
    q = points[1:]
    assert ordered < 0.2 * (q[1:] - q[:-1]).norm(dim=-1).mean()
    assert morton_order(points[:1]).tolist() == [0]
    assert morton_order(points[:0]).tolist() == []


@pytest.mark.parametrize("model_cls", [GaussianModel, Gaussian2DModel])
def test_sort_by_position_moves_everything_together(model_cls):
    n = 60
    state = _stepped_state(model_cls, n=n, track_pixel_count=True)
    tag = torch.arange(n, dtype=torch.float32)
    state.filter_3d = tag.clone()
    state.grad_accum, state.grad_count, state.pixel_count = tag + 1, tag + 2, tag + 3
    rows = {k: v.detach().clone() for k, v in state.model.raw_rows().items()}
    opt = state.optimizer
    moments = [
        (opt.state[p]["exp_avg"].clone(), opt.state[p]["exp_avg_sq"].clone())
        for p in state.model.parameters()
    ]
    steps = [float(opt.state[p]["step"]) for p in state.model.parameters()]

    state.sort_by_position()

    order = state.filter_3d.long()
    assert not torch.equal(order, torch.arange(n))
    assert torch.equal(order.sort().values, torch.arange(n))
    for k, v in state.model.raw_rows().items():
        assert torch.equal(v.detach(), rows[k][order])
    for p, (m, v), s in zip(state.model.parameters(), moments, steps, strict=True):
        assert torch.equal(state.optimizer.state[p]["exp_avg"], m[order])
        assert torch.equal(state.optimizer.state[p]["exp_avg_sq"], v[order])
        assert float(state.optimizer.state[p]["step"]) == s
    assert torch.equal(state.grad_accum, order + 1.0)
    assert torch.equal(state.grad_count, order + 2.0)
    assert torch.equal(state.pixel_count, order + 3.0)
