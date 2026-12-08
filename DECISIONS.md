# DECISIONS.md — Architectural Decision Record

## ADR-001: Native Windows Execution with Isolated Python 3.14 + Python 3.10 Subprocess Split
- **Context**: System has Python 3.14.6 (FastAPI, OpenCV 5.0, Open3D 0.20.0), Node 26.2.0, and NVIDIA RTX 4050 (6 GB VRAM), but no Visual Studio C++ compiler (`cl.exe`) or system CUDA Toolkit (`nvcc`). `gsplat 1.5.3` provides prebuilt Windows CUDA wheels only for Python 3.10 + PyTorch 2.4.1+cu124. WSL2 has no installed distributions.
- **Decision**: Execute natively on Windows 11. Run FastAPI, ingestion, frame analysis, COLMAP orchestration, Open3D, and evaluation in Python 3.14; invoke `gsplat 1.5.3` CUDA training inside an isolated Python 3.10 subprocess via typed JSON config and JSONL telemetry.
- **Consequences**: Zero C++ compiler needed, instant VRAM cleanup on job completion/cancellation, and clean trainer replaceability.

## ADR-002: Apache-2.0 / BSD-3-Clause / MIT Baseline Stack (Avoid Inria Research-Only Rasterizer)
- **Context**: Original 3DGS (`diff-gaussian-rasterization`) and many academic derivatives carry non-commercial research licenses. `gsplat 1.5.3` (Apache-2.0) natively implements standard 3DGS (`DefaultStrategy`), AbsGS (`absgrad=True`), Mip-Splatting (`rasterize_mode="antialiased"`), MCMC bounded budgets (`MCMCStrategy`), 2DGS, and 3DGUT (`with_ut=True`).
- **Decision**: Use `gsplat 1.5.3` as the sole Gaussian engine and COLMAP 4.2.1 (`BSD-3-Clause`) for SfM. Keep AGPL/research-only tools optional and isolated as external CLIs/adapters.

## ADR-003: Configurable External Storage Outside OneDrive Sync Root
- **Context**: The source workspace lives under `OneDrive\Desktop\NammaspaceV2`, and large videos, frames, COLMAP databases, and checkpoints would stall OneDrive sync and exhaust user quotas.
- **Decision**: Default runtime storage (`POLYCAM_STORAGE_DIR`) to `%LOCALAPPDATA%\PolycamV2\storage` (configurable via CLI flag, environment variable, or `config/local_tools.json`), while supporting configurable local paths for external binaries (`ffmpeg`, `colmap`, `splat-env`). Never modify the sibling `NammaSpace` repository.

## ADR-004: Unified Scene-to-Viewer Transform (`scene_to_viewer_matrix`)
- **Context**: COLMAP and `gsplat` operate in OpenCV `+Y` down world coordinates; Three.js, Spark, and GLTF meshes expect `+Y` up. Inconsistent ad-hoc flips cause misaligned camera frustums, sparse points, splats, and meshes.
- **Decision**: Keep reconstruction coordinates canonical in `OPENCV_COLMAP_Y_DOWN` across stages 6–12 and compute a single explicit `4x4` `scene_to_viewer_matrix` (gravity-aligned from registered camera up-vectors, falling back to `Rx(180°)`). Store it in `dataset.json` and apply the exact same matrix to splats, sparse points, camera trajectory, and exported viewer meshes.

## ADR-005: Hardware-Aware Resource Budgets (Updated for RTX 4090 / 64 GB Workstation)
- **Context**: Originally tuned for an RTX 4050 Laptop (6 GB VRAM / 16 GB RAM) with hardcoded `5.4 GB` VRAM limits, `1280 px` caps, CPU-resident float32 images, and `400k` init caps. Migrated to an Intel i9-13900K (24C/32T), 63.69 GB RAM, and NVIDIA RTX 4090 (23.99 GB total / ~22.6 GB free VRAM).
- **Decision**: Compute dynamic budgets in `config/hardware.py` (~85% of live free VRAM = `~19.2 GB`, ~85% of free RAM capped at `52 GB`, P+E-core-aware thread counts). Enable TF32, 3-tier `uint8` image caching (`gpu_uint8` / `cpu_pinned` / `disk`), GPU Bundle Adjustment, and higher resolution/Gaussian presets (`high_quality`, `max_fidelity`, `experimental_extreme`), while retaining single-job GPU locking and explicit fallback recording.

## ADR-006: Genuine Evaluation via Deterministic Held-Out Splits
- **Context**: Training-view PSNR hides overfitting, floaters, and geometric drift.
- **Decision**: Hold out every `N`-th frame (`heldout_stride`, e.g., `8`) *after* pose registration (or with fixed pose registration) strictly for evaluation, reporting PSNR, SSIM, and LPIPS (when available) alongside registration rate, reprojection error, and floater ratios.
