"""Loads a NeRF-Synthetic ("Blender") scene -- the chair/lego/... scenes of
the original NeRF paper -- into Camera objects and images.

Expects the released layout:
    <scene_root>/transforms_{train,val,test}.json
    <scene_root>/{train,val,test}/r_*.png   (800x800 RGBA)

Each frame's `transform_matrix` is camera-to-world in Blender/OpenGL axes
(x right, y up, camera looking down -z). This pipeline's cameras are
OpenCV-style (x right, y down, looking down +z), so the y and z camera axes
are flipped before inverting to world-to-camera.

The images have a transparent background. They are composited over
`background` (white by default, the standard protocol every published
NeRF-Synthetic number uses), and training should render with the same
background colour.

There is no sparse point cloud: the standard 3DGS recipe initialises from
random points in a cube around the object, see `random_init_points`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from metalsplat.camera import Camera
from metalsplat.data.colmap import ImageStore

# Blender camera axes -> OpenCV camera axes: flip y (up -> down) and z
# (backward -> forward).
_GL_TO_CV = np.diag([1.0, -1.0, -1.0]).astype(np.float64)


@dataclass
class BlenderScene:
    cameras: list[Camera]
    images: ImageStore  # indexes to (H, W, 3) float32 in [0, 1], aligned with `cameras`
    image_names: list[str]
    alphas: ImageStore  # indexes to (H, W, 1) float32 opacity in [0, 1]
    background: tuple[float, float, float]  # what `images` are composited on

    def image_on(self, index: int, background: torch.Tensor) -> torch.Tensor:
        """Image `index` composited on `background`, a (3,) colour.

        Training against a new random colour each step keeps splats from
        posing as the background: on a fixed white one, white splats floating
        around the object cost nothing, and 2DGS's normal loss rewards them.
        """
        image = self.images[index]
        change = background.to(image) - image.new_tensor(self.background)
        return image + change * (1.0 - self.alphas[index])


def load_blender_scene(
    scene_root: str | Path,
    split: str = "train",
    device: str | torch.device = "cpu",
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
    downscale: float = 1.0,
) -> BlenderScene:
    """`downscale` (>=1.0) resizes every image by `1/downscale`; the
    intrinsics follow the resized size."""
    scene_root = Path(scene_root)
    with open(scene_root / f"transforms_{split}.json") as f:
        meta = json.load(f)
    fov_x = float(meta["camera_angle_x"])
    bg = np.asarray(background, dtype=np.float32)

    cameras: list[Camera] = []
    images: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    names: list[str] = []
    for frame in meta["frames"]:
        path = scene_root / frame["file_path"]
        if path.suffix == "":
            path = path.with_suffix(".png")
        pil = Image.open(path).convert("RGBA")
        if downscale != 1.0:
            size = (round(pil.width / downscale), round(pil.height / downscale))
            pil = pil.resize(size, Image.Resampling.LANCZOS)
        w, h = pil.size

        rgba = np.asarray(pil, dtype=np.float32) / 255.0
        rgb = rgba[..., :3] * rgba[..., 3:4] + bg * (1.0 - rgba[..., 3:4])
        rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)

        # Square pixels; Blender's camera_angle_x is the horizontal FOV.
        focal = 0.5 * w / math.tan(0.5 * fov_x)

        c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
        R_cw = c2w[:3, :3] @ _GL_TO_CV  # camera-to-world rotation, CV axes
        center = c2w[:3, 3]
        R_wc = R_cw.T
        t_wc = -R_wc @ center

        cameras.append(
            Camera(
                R_wc=torch.from_numpy(R_wc.astype(np.float32)),
                t_wc=torch.from_numpy(t_wc.astype(np.float32)),
                fx=focal,
                fy=focal,
                cx=0.5 * w,
                cy=0.5 * h,
                img_width=w,
                img_height=h,
            ).to(device)
        )
        images.append(torch.from_numpy(rgb_u8).to(device))
        alphas.append(torch.from_numpy(np.array(pil)[..., 3:]).to(device))
        names.append(path.name)

    return BlenderScene(
        cameras=cameras,
        images=ImageStore(images),
        image_names=names,
        alphas=ImageStore(alphas),
        background=background,
    )


def random_init_points(
    n: int = 100_000,
    bound: float = 1.3,
    device: str | torch.device = "cpu",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference 3DGS initialisation for synthetic scenes: `n` points
    uniform in the cube [-bound, bound]^3 with uniform random colours.
    Returns (points (n, 3), colors (n, 3) in [0, 1])."""
    points = (torch.rand(n, 3, generator=generator) * 2.0 - 1.0) * bound
    colors = torch.rand(n, 3, generator=generator)
    return points.to(device), colors.to(device)
