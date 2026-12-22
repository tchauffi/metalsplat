import json

import numpy as np
import torch
from PIL import Image

from metalsplat.data.blender import load_blender_scene, random_init_points


def _write_scene(root, c2w, size=16):
    (root / "train").mkdir()
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[..., 0] = 255  # red, half transparent
    rgba[..., 3] = 128
    Image.fromarray(rgba, "RGBA").save(root / "train" / "r_0.png")
    meta = {
        "camera_angle_x": 2 * np.arctan(0.5),  # focal = width
        "frames": [{"file_path": "./train/r_0", "transform_matrix": c2w.tolist()}],
    }
    (root / "transforms_train.json").write_text(json.dumps(meta))


def test_blender_camera_looks_at_origin_with_z_up(tmp_path):
    # Blender camera at +y*4 looking at the origin, world +z up: camera -z
    # points along world -y, camera +y along world +z.
    c2w = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 4], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64
    )
    c2w[:3, 0] = [-1, 0, 0]  # right = -x keeps the basis right-handed
    _write_scene(tmp_path, c2w)
    scene = load_blender_scene(tmp_path, "train")
    cam = scene.cameras[0]

    assert torch.allclose(cam.position, torch.tensor([0.0, 4.0, 0.0]), atol=1e-5)
    assert torch.det(cam.R_wc).item() > 0.99
    assert abs(cam.fx - 16.0) < 1e-6 and cam.fy == cam.fx
    assert cam.cx == cam.cy == 8.0

    origin = cam.t_wc  # the origin in camera coordinates
    assert origin[2] > 0  # in front of the camera
    above = cam.R_wc @ torch.tensor([0.0, 0.0, 1.0]) + cam.t_wc
    v = cam.fy * above[1] / above[2] + cam.cy
    assert v < cam.cy  # world-up projects above the image centre


def test_blender_alpha_composited_over_background(tmp_path):
    _write_scene(tmp_path, np.eye(4))
    img = load_blender_scene(tmp_path, "train", background=(1.0, 1.0, 1.0)).images[0]
    a = 128 / 255
    expected = torch.tensor([1.0, 1.0 - a, 1.0 - a])
    assert torch.allclose(img[0, 0], expected, atol=1 / 255)


def test_image_on_another_background(tmp_path):
    _write_scene(tmp_path, np.eye(4))
    scene = load_blender_scene(tmp_path, "train")
    background = torch.tensor([0.2, 0.9, 0.4])
    a = 128 / 255
    expected = a * torch.tensor([1.0, 0.0, 0.0]) + (1 - a) * background
    got = scene.image_on(0, background)
    assert got.shape == (16, 16, 3)
    assert torch.allclose(got, expected.expand(16, 16, 3), atol=1 / 255)


def test_random_init_points_in_bounds():
    pts, cols = random_init_points(1000, bound=1.3)
    assert pts.shape == (1000, 3) and cols.shape == (1000, 3)
    assert pts.abs().max() <= 1.3 and 0 <= cols.min() and cols.max() <= 1
