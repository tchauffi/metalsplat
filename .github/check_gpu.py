"""Reports whether this machine's GPU can run MetalSplat, by rendering and
backpropagating through a small scene. Exits 1 if it cannot."""

import platform
import sys

import torch

print(f"macOS {platform.mac_ver()[0]}, torch {torch.__version__}")
print(f"MPS built: {torch.backends.mps.is_built()}")
print(f"MPS available: {torch.backends.mps.is_available()}")
if not torch.backends.mps.is_available():
    sys.exit("No usable GPU: the MPS tests will be skipped.")
print(f"GPU: {torch.backends.mps.get_name()}")
print(f"Recommended max memory: {torch.mps.recommended_max_memory() / 2**30:.2f} GiB")

from metalsplat import GaussianModel, render
from metalsplat.camera import Camera

model = GaussianModel.random(1000, device="mps")
camera = Camera.look_at(
    torch.tensor([0.0, 0.0, 4.0]),
    torch.zeros(3),
    torch.tensor([0.0, 1.0, 0.0]),
    fx=80.0, fy=80.0, cx=32.0, cy=32.0, img_width=64, img_height=64,
).to("mps")  # fmt: skip
image = render(model, camera)
image.sum().backward()
grad = model.means.grad.abs().sum().item()
print(f"Rendered: max {image.max().item():.3f}, gradient sum {grad:.3e}")
if not (image.max().item() > 0 and grad > 0):
    sys.exit("The GPU ran but produced an empty render or gradient.")
print("GPU works.")
