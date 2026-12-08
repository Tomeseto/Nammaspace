# EVALUATION.md — Reconstruction Evaluation Methodology

Polycam V2 never relies solely on training-set PSNR to judge reconstruction quality.

## 1. Held-Out Generalization Protocol
1. **Deterministic Train/Val Split**: Given registered frames sorted by timestamp, every `N`-th frame (`heldout_stride`, default `8`, excluding the first and last frames so endpoints are anchored) is held out exclusively for validation (`split = "val"`).
2. **Same-Seed / Frozen-Split Comparisons**: When comparing algorithm changes (e.g., SIFT vs ALIKED+LightGlue, `DefaultStrategy` vs `AbsGS`, `antialiased=False` vs `True`), hold all other parameters and splits constant.
3. **Fixed Camera Paths**: Fixed-viewpoint renders are saved for every run (`eval/renders/val_*.png`) so two runs can be visually inspected from identical poses.

## 2. Quantitative Metrics
- **Visual Fidelity (Held-out Views)**:
  - `PSNR` (dB, higher better)
  - `SSIM` (0–1, higher better)
  - `LPIPS` (AlexNet perceptual distance when `lpips` is available in `splat-env`, lower better)
- **Floater & Density Diagnostics**:
  - Total Gaussian count & opacity distribution (`pct_opacity_below_0.02`, `pct_opacity_above_0.9`)
  - Mean/max scale outliers (needle-like streak heuristic)
- **Geometric & Pose Quality**:
  - Frame registration completeness (`registered_count / selected_count`)
  - Disconnected SfM component count (must be `1` for primary scene)
  - Mean/median COLMAP reprojection error (px)
  - Trajectory jump / smoothness anomalies
  - Mesh-to-splat alignment (when mesh generated)
- **Compute & Rendering Efficiency**:
  - Total duration & per-stage wall-clock timing
  - Peak GPU VRAM (MiB)
  - Exported asset sizes (`.ply`, `.spz`, `.sog`, `.glb`)
  - Web viewer frame time (median & p95 ms/frame)

## 3. Human Visual Evaluation Rubric (Target Weights)
- Sharpness & fine details: **25%**
- Absence of floaters & streaks: **20%**
- Geometry accuracy: **20%**
- Walkthrough consistency: **15%**
- Surface completeness: **10%**
- Rendering performance: **5%**
- Colour consistency: **5%**

Human visual inspection in the 3D viewer remains the final quality gate.
