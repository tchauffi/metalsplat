import pytest
import torch

from metalsplat import Gaussian2DModel
from metalsplat.training import surface_aligned_quats

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "normal", [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.3, -0.8, 0.52)]
)
def test_disks_lie_flat_on_a_plane(device, normal):
    n = torch.nn.functional.normalize(torch.tensor(normal), dim=0)
    basis = torch.linalg.svd(n[None])[2][1:]  # two directions within the plane
    g = torch.Generator().manual_seed(0)
    points = (torch.rand(3000, 2, generator=g) * 4.0) @ basis + 5.0

    quats = surface_aligned_quats(points.to(device))

    assert quats.device.type == device and quats.dtype == torch.float32
    model = Gaussian2DModel(points.to(device), quats=quats)
    assert ((model.normals.cpu() @ n).abs() > 0.9999).all()


def test_fewer_points_than_neighbors():
    quats = surface_aligned_quats(torch.eye(3))  # three points: the plane x+y+z=1
    normals = Gaussian2DModel(torch.eye(3), quats=quats).normals
    assert torch.allclose(normals.sum(-1).abs(), torch.full((3,), 3**0.5), atol=1e-4)
