# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.0] - 2026-12-23

2DGS trains 1.8x faster and much better: a wrong gradient in its normal loss,
there since 0.2.0, is fixed. 3DGS training is 10% faster.

**2DGS users:** put a normal loss weight that was lowered to keep training
stable back to about 0.05, and train again. Existing models still render the
same.

### Added

- `examples/train_blender_2dgs.py`: 2DGS on NeRF-Synthetic scenes, trained
  on random background colours. Lego: 33.57 dB with 84k gaussians.
- `load_blender_scene` keeps each image's transparency (`BlenderScene.alphas`),
  and `BlenderScene.image_on` composites a view on any background colour.
- `metalsplat.training.surface_aligned_quats`: initial 2DGS orientations
  that lay each disk flat on the point cloud around it, used by
  `train_garden_2dgs.py`. Garden: 301k -> 238k gaussians at the same quality
  (26.52 -> 26.67 dB), ground disks 15 -> 9 degrees from flat.
- `examples/profile_step_2dgs.py`: times every stage of a 2DGS training
  step, as `profile_step.py` does for 3DGS.

### Changed

- A 2DGS training step is 1.8x faster: 26.1 -> 14.1 ms on garden (383k
  gaussians, 648x420), with bit-identical render outputs. The rasterizer
  skips the splats that cannot reach each 8x4 pixel block (forward +
  backward 15.3 -> 6.9 ms, a render 7.4 -> 4.5 ms), and
  `normal_consistency_loss` runs as one fused Metal kernel each way on MPS
  (both regularizers 5.0 -> 0.9 ms).
- The 3DGS rasterizer skips, for each 8x4 pixel block of a tile, the
  gaussians that cannot reach that block, forward and backward, with
  bit-identical images. Lego (245k gaussians, 800x800): a training step
  17.5 -> 15.6 ms, a render 5.8 -> 5.2 ms.
- A `tile_size` too large for the GPU raises an error naming the limit. M1-class
  GPUs run 32x32 tiles without the block culling (3DGS), which they have too
  few registers for; the default 16x16 has it everywhere.

### Fixed

- 2DGS's `normal_consistency_loss` gradient: `render_2dgs`'s `final_T` is now
  differentiable, so the expected depth `depth / (1 - final_T)` is
  differentiated in full. It ignored the denominator, which made the loss's
  gradient 16-50x too large and unrelated in direction to the right one.
  Garden, 15k steps, loss weight now the paper's 0.05: 25.72 -> 26.52 dB with
  504k -> 301k gaussians, and the ground's rendered normals 37 -> 4 degrees
  from flat. A lego run at the paper's weights no longer collapses. Loops that
  pass `1 - final_T` need no change; retune a normal weight lowered to
  compensate.
- `examples/profile_step.py` times the fused SH colour and activation
  kernels that `render()` uses, not the PyTorch ops they replaced.
- The source distribution is a pax tar archive, the format PyPI will
  require; 0.4.1's used GNU headers. Building from source now needs
  `uv_build` 0.13 or newer.

## [0.4.1] - 2026-12-22

The first version on PyPI: `uv add metalsplat` or `pip install metalsplat`.
The code is the same as in 0.4.0.

### Added

- GitHub releases are published to PyPI, after testing the wheel against the
  newest versions of its dependencies.
- README: installation instructions, and acknowledgements of the research
  this package builds on.

## [0.4.0] - 2026-12-22

Training steps are 3.5-4.6x faster than in 0.3.0 and renders 1.5x faster.
Existing code keeps working unchanged; a hand-written training loop should
also call `GaussianTrainingState.sort_by_position` every 1000 steps for the
last 2-5%. Same trained models, views and loss, on an M3 Pro:

| | Training step | Render |
|---|---|---|
| lego, 245k gaussians, 800x800 | 65.6 -> 16.6 ms | 124 -> 185 fps |
| garden, 328k gaussians, 648x420 | 37.2 -> 10.5 ms | 187 -> 287 fps |
| garden, 328k gaussians, 1297x840 | 76.9 -> 16.7 ms | 119 -> 186 fps |

The figures in the entries below were each measured against the code just
before that change.

### Added

- NeRF-Synthetic ("Blender") scene loader (`metalsplat.data.load_blender_scene`,
  `random_init_points`) and benchmark scripts: `examples/train_blender.py`
  (standard protocol, all 200 test views) and `examples/evaluate_blender.py`
  (PSNR, SSIM and LPIPS-VGG; LPIPS is in the optional `eval` dependency
  group). Plain 3DGS rendering and a fixed densification threshold by
  default: 33.06 PSNR / 0.9687 SSIM / 0.0382 LPIPS averaged over the 8
  scenes, against 33.31 PSNR for the 3DGS paper.
- `metalsplat.strategy.FastGSStrategy` (`--strategy fastgs` in
  `train_blender.py` and `train_garden.py`): FastGS's multi-view consistent
  densification and pruning. A gaussian splits or clones only if it is
  blended into enough of the worst-L1 pixels of 10 sampled views, and
  after step 15000 gaussians scoring highest on those pixels (weighted by
  each view's loss) or with opacity under 0.1 are pruned every 3000 steps.
  `metalsplat.rendering.contribution_counts` gives the per-gaussian counts
  (a new forward-only kernel). Against the default strategy: lego 243k ->
  70k gaussians, 35.52 -> 34.62 PSNR, 11.1 -> 6.1 min; ficus 146k -> 33k,
  -0.15 dB; garden 328k -> 214k, -0.17 dB.
- `SparseAdam` param groups take `rest_interval`, to update the SH bands
  above DC only every N steps at N times the learning rate (Taming 3DGS's
  schedule), and `render(sh_rest_grad=False)` skips their gradient on the
  other steps. `train_blender.py --sh-interval 16` uses both; the default
  is unchanged. Lego: 9.6 -> 8.8 min, 35.50 -> 35.18 PSNR; materials:
  7.9 -> 7.4 min, 29.99 -> 30.05 PSNR but 0.0443 -> 0.0462 LPIPS.
- `examples/profile_step.py`: times every stage of a training step on a
  trained model (forward and backward per pipeline stage, optimizer,
  strategy), against the un-instrumented step, with tile-list counters.
- `metalsplat.strategy`: densification as swappable strategies.
  `DefaultStrategy` is the existing 3DGS adaptive density control (split,
  clone, prune, opacity reset); `MCMCStrategy` is 3DGS-MCMC (fixed budget,
  relocation of dead gaussians, opacity-gated position noise, opacity and
  scale regularisation). `examples/train_blender.py --strategy mcmc
  --cap-max N` selects it. MCMC updates every gaussian each step, not only
  the visible ones: with visible-only updates, near-transparent gaussians
  pushed out of view by its noise were never regularised or relocated and
  drifted away (42% of mic's budget, up to 23 km from the object). On mic,
  lego and materials at the default strategy's gaussian counts: +1.03,
  -0.30 and +0.23 dB.

### Changed

- SSIM and `SparseAdam` now run as fused Metal kernels on MPS. SSIM
  forward+backward is 8x faster at 800x800, and a 30k-step NeRF-Synthetic
  lego run trains 2.2x faster (42.8 -> 19.8 min) at the same test quality.
  `ssim(fused=False)`, `gaussian_splatting_loss(fused_ssim=False)` and
  `SparseAdam(fused=False)` select the previous PyTorch implementations.
- SSIM and the training loss's L1 term run as one tiled Metal kernel
  each way (`metalsplat.ops.ssim.fused_ssim_and_l1`, used by
  `gaussian_splatting_loss` and `ssim`). Each 16x16 tile and its halo is
  loaded into threadgroup memory once per channel and blurred there,
  replacing four SSIM passes over device memory plus the L1 ops. The SSIM
  map is the same as before, not merely close. 800x800: loss forward +
  backward 4.0 -> 1.4 ms, a lego training step 33.7 -> 31.2 ms. Windows
  wider than 11 pixels keep the four-pass kernels.
- The renderers colour gaussians and activate their scales and
  quaternions inside the Metal kernels. `metalsplat.ops.sh.sh_colors`
  computes `max(eval_sh(sh, normalize(means - camera)) + 0.5, 0)` in one
  kernel each way (it replaces ~10 PyTorch ops, and its backward writes
  coalesced gradients instead of three strided passes), and the
  projection kernels take `raw_scales`/`raw_quats` directly
  (`project_raw_gaussians`, `project_gaussians_2dgs(raw_params=True)`).
  Lego, 245k gaussians, 800x800: SH colour forward+backward 4.8 -> 2.2
  ms, a training step 33.6 -> 29.4 ms. 2DGS render forward+backward
  55.4 -> 50.9 ms.
- Faster rasterizer backward and forward, for 3DGS and 2DGS, with the
  same output. The backward skips the SIMD-group reductions and atomics
  for a gaussian none of the group's pixels composited, and starts each
  tile at its deepest last contributor rather than at the end of its
  list. The forward stages gaussians through threadgroup memory and stops
  a tile once all its pixels have saturated. Lego, 245k gaussians,
  800x800: rasterize backward 12.4 -> 8.1 ms, forward 4.0 -> 3.5 ms, a
  training step 32.5 -> 27.9 ms. 2DGS backward 35.5 -> 28.3 ms.
- Training keeps the gaussians in Z-order: every 1000 steps the strategies
  and the garden scripts call `GaussianTrainingState.sort_by_position`, so
  that a tile's gaussians are close in memory. A training step 16.8 -> 16.5
  ms on lego (245k gaussians, 800x800), 10.9 -> 10.4 ms on garden (328k,
  648x420); renders are 4-5% faster. The order of gaussians at exactly
  equal depth may change, which affects under 0.1% of pixels.
- The 3DGS rasterizer backward writes each gaussian's gradient once per
  tile instead of once per SIMD group: the groups' partial sums are merged
  in threadgroup memory first. Same gradients up to rounding. Lego (245k
  gaussians, 800x800): backward 7.5 -> 6.1 ms, a training step 18.5 ->
  17.2 ms; garden (328k, 648x420): 3.9 -> 3.2 ms and 12.5 -> 11.7 ms.
- `GaussianTrainingState.record_visibility` no longer makes the CPU wait
  for the GPU every step, and one kernel replaces the gathers and
  `searchsorted` after the tile sort: a training step 19.7 -> 19.0 ms on
  lego (245k gaussians, 800x800), 12.6 -> 12.0 ms on garden (328k,
  648x420), with identical output.
- 3DGS tile binning puts each gaussian only in the tiles its ellipse
  overlaps, not every tile of its bounding rectangle, with bit-identical
  renders. Lego, 245k gaussians, 800x800: 21% fewer (gaussian, tile)
  pairs, a training step 23.5 -> 22.0 ms. Garden, 328k gaussians,
  648x420: 16% fewer, 14.0 -> 13.5 ms.
- `MCMCStrategy`'s position noise runs as one fused Metal kernel on MPS
  (`metalsplat.strategy.perturb_positions`), drawing its own normals from
  a seed taken from torch's generator: 7.4 -> 0.09 ms per step at 245k
  gaussians, a 16% faster MCMC step (lego, 800x800). Same distribution,
  different random stream from `torch.randn`. CPU keeps the PyTorch path.

### Fixed

- `SparseAdam` leaked ~1.5 MB of host memory per step on MPS (~13 GB by
  step 15k of a 30k-step run): its PyTorch path ran element-wise ops on a
  visible-row count that changes every step, and MPS caches a compiled
  graph per shape. The fused kernel has no shape-dependent ops.

### Security

- The lock file moves Pillow from 12.3.0 to 13.0.0, which fixes several
  published vulnerabilities, some of them in reading crafted images (#31).
  The minimum version is still 12.3.0, so existing installs need
  `pip install -U pillow`.

## [0.3.0] - 2026-09-29

Bug fixes, and training aligned with the reference 3DGS and 2DGS
implementations.

### Added

- `metalsplat.training.GaussianTrainingState`: keeps the model, optimizer,
  densification accumulators and 3D filter consistent through every
  densify, seed and prune.
- `SparseAdam` param groups take `lr_scale`; `sh_lr_scale` gives the SH
  bands above DC 1/20 of the DC learning rate, as the reference does.
- `metalsplat.losses.psnr`, which clamps predictions to [0, 1] like the
  reference evaluation.
- `densify_and_prune` can prune gaussians that are too large in world or
  screen space (`max_world_size`, `max_screen_size`), and `RenderAux`
  exposes the projected radii.
- `save_ply(filter_3d=...)` bakes the Mip-Splatting 3D filter into the file.
- Seeding, pruning and cleanup accept 2DGS models too.

### Changed

- SH colour is clamped at 0, as in the reference rasterizer.
- Densification splits and clones before it prunes, keeps pruning once
  `max_points` is reached, and never exceeds that cap.
- 2DGS splats are binned by their exact screen footprint: identical renders
  on the trained garden model, 2x faster. `project_gaussians_2dgs` returns
  rectangles instead of radii and conics, `rasterize_gaussians_2dgs` takes
  them, and `eps2d` is gone from `render_2dgs`.
- `reset_opacity` takes the optimizer and zeroes the opacity's Adam moments.
- The garden scripts use the reference learning rates, split size and
  world-size pruning, and derive camera-based quantities from the training
  views only.
- `KMP_DUPLICATE_LIB_OK` is set only when a COLMAP scene is loaded, not when
  `metalsplat.data` is imported.
- The Metal ops raise an error for tensors of the wrong device, dtype or
  shape. The 3DGS depth map and `final_T`, which have no gradient, no longer
  claim to require one.

### Fixed

- Wrong gradients from the rasterizer backward with `tile_size` under 16.
- Gaussians cut off at tile borders and at the edge of the image.
- `eval_sh` read other gaussians' coefficients when asked for a higher
  degree than the model stores.
- The 3D filter's radius was sqrt(5) times too small.
- Rebuilding a model during densify, prune or seed clamped its opacities and
  normalised its quaternions; carried-over gaussians are now bit-identical.
- COLMAP intrinsics are rescaled per axis for downsampled images.
- Seeding took its fallback depth from gaussians outside the view.
- Models with no gaussians can be exported.

## [0.2.0] - 2026-09-21

### Added

- 2D Gaussian Splatting pipeline (Huang et al. 2024): `Gaussian2DModel`,
  `render_2dgs`, and hand-written Metal kernels for projection and
  rasterization, parallel to the existing 3DGS pipeline.
- Exact per-pixel ray-splat intersection (no EWA/affine approximation),
  yielding genuinely differentiable depth and normal outputs.
- Depth distortion and normal-consistency regularizers
  (`distortion_loss`, `normal_consistency_loss`), gated to activate
  partway through training.
- AbsGS-style densification and adaptive density control for
  `Gaussian2DModel` (`densify_and_prune_2dgs`, `prune_low_opacity_2dgs`).
- Loss-driven gaussian seeding for regions with little or no initial
  coverage.
- `.ply` export/import for `Gaussian2DModel`, matching the official 2DGS
  reference implementation's layout, plus viewer-compatible synthetic
  `scale_2` output.
- Real-scene training example (`examples/train_garden_2dgs.py`) using the
  paper's own hyperparameters, and an image-fitting smoke test
  (`examples/fit_image_2dgs.py`).
- Orbit video rendering with RGB and surface-normal panes
  (`examples/render_video_2dgs.py`).
- Pure-PyTorch reference implementations for every new kernel-backed
  stage, used as the numerical oracle in tests and as a CPU-compatible
  fallback.

## [0.1.0] - 2026-09-09

Initial release.

### Added

- Differentiable 3D Gaussian Splatting rasterizer for PyTorch, running on
  Apple Silicon via the MPS backend with hand-written Metal compute kernels
  (project, tiling, rasterize, spherical harmonics).
- `GaussianModel` / `Camera` / `render` core API, with forward and backward
  passes for the projection and rasterization stages.
- Depth pass alongside the RGB render, and AbsGS-style absolute
  screen-space gradients for densification.
- Adaptive density control: gradient-driven split/clone, opacity reset,
  and low-opacity pruning.
- Loss-driven gaussian seeding for regions with little or no initial
  coverage.
- Spherical harmonics up to degree 2 for view-dependent color, plus a
  3D smoothing (Mip-Splatting) filter and a frustum-clamped EWA Jacobian.
- `SparseAdam` optimizer, visibility-aware to speed up training on
  partially-visible gaussians.
- COLMAP scene loading (`metalsplat.data.colmap`) via `pycolmap`.
- `.ply` export/import and post-training cleanup utilities.
- Pure-PyTorch reference implementations for every kernel-backed stage,
  used as the numerical oracle in tests and as a CPU-compatible fallback.
- Example scripts: image fitting, real-scene training, orbit video
  rendering, evaluation, and a pipeline benchmark.
- GitHub Actions CI running the test suite on macOS.
- Ruff-based linting/formatting with pre-commit hooks.
- MIT license, PyPI classifiers, keywords, and project URLs.

[Unreleased]: https://github.com/tchauffi/metalsplat/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/tchauffi/metalsplat/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/tchauffi/metalsplat/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/tchauffi/metalsplat/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/tchauffi/metalsplat/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/tchauffi/metalsplat/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/tchauffi/metalsplat/releases/tag/v0.1.0
