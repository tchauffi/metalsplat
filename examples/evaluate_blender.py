"""Scores a trained .ply on a NeRF-Synthetic scene's test views: PSNR, SSIM
and LPIPS (VGG, as the 3DGS paper reports it), and writes where the error
is so quality losses can be traced to what the scene contains.

LPIPS needs the optional `eval` dependency group (`uv sync --group eval`);
its first use downloads the VGG16 ImageNet weights.

Usage:
    uv run --group eval python examples/evaluate_blender.py \\
        --ply examples/blender_out/lego/lego.ply --data path/to/lego
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from metalsplat import render
from metalsplat.data.blender import load_blender_scene
from metalsplat.export import load_ply
from metalsplat.losses import psnr, ssim

DEVICE = "mps"


def _nchw(image: torch.Tensor) -> torch.Tensor:
    """(H, W, 3) in [0, 1] -> (1, 3, H, W) in [-1, 1], as LPIPS expects."""
    return image.permute(2, 0, 1).unsqueeze(0) * 2 - 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="error maps + json")
    parser.add_argument("--split", default="test")
    parser.add_argument("--downscale", type=float, default=None)
    parser.add_argument("--antialias", action=argparse.BooleanOptionalAction)
    parser.add_argument("--eps2d", type=float, default=None)
    args = parser.parse_args()

    # Render exactly as the model was trained: train_blender.py records its
    # settings next to the .ply. A mismatch is not an error anywhere, just
    # a wrong score. Explicit flags override; without either, plain 3DGS.
    trained = {}
    results = args.ply.parent / "results.json"
    if results.exists():
        trained = json.loads(results.read_text())
    downscale = args.downscale
    if downscale is None:
        downscale = trained.get("downscale", 1.0)
    antialias = args.antialias
    if antialias is None:
        antialias = trained.get("antialias", False)
    eps2d = args.eps2d
    if eps2d is None:
        eps2d = trained.get("eps2d", 0.3)
    print(f"rendering at downscale {downscale}, antialias {antialias}, eps2d {eps2d}")

    import lpips  # optional dependency, see the module docstring

    lpips_vgg = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()
    model = load_ply(args.ply, device=DEVICE)  # the 3D filter is baked in
    scene = load_blender_scene(
        args.data.expanduser(), args.split, device=DEVICE, downscale=downscale
    )
    background = torch.ones(3, device=DEVICE)
    out = args.out or args.ply.parent / "eval"
    out.mkdir(parents=True, exist_ok=True)

    per_view = {}
    err_sum = None
    with torch.no_grad():
        for cam, gt, name in zip(scene.cameras, scene.images, scene.image_names):
            pred = render(
                model,
                cam,
                background=background,
                antialias=antialias,
                eps2d=eps2d,
            ).clamp(0, 1)
            per_view[name] = {
                "psnr": psnr(pred, gt).item(),
                "ssim": ssim(pred, gt, fused=False).item(),
                "lpips": lpips_vgg(_nchw(pred), _nchw(gt)).item(),
            }
            err = (pred - gt).abs().mean(-1)  # (H, W) mean abs error
            err_sum = err if err_sum is None else err_sum + err

    def mean(key):
        return float(np.mean([v[key] for v in per_view.values()]))

    summary = {k: mean(k) for k in ("psnr", "ssim", "lpips")}
    print(
        f"{args.ply.name}: PSNR {summary['psnr']:.2f}  SSIM {summary['ssim']:.4f}  "
        f"LPIPS {summary['lpips']:.4f}  ({len(per_view)} {args.split} views)"
    )
    with open(out / "metrics.json", "w") as f:
        json.dump({"summary": summary, "per_view": per_view}, f, indent=2)

    # Average error over all views, and the worst view's error map, as images.
    avg = (err_sum / len(per_view)).cpu().numpy()
    Image.fromarray(
        (np.clip(avg / max(avg.max(), 1e-8), 0, 1) * 255).astype(np.uint8)
    ).save(out / "mean_abs_error.png")
    worst = min(per_view, key=lambda k: per_view[k]["psnr"])
    print(f"worst view: {worst} ({per_view[worst]['psnr']:.2f} dB)")


if __name__ == "__main__":
    main()
