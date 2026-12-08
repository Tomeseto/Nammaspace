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

## ADR-005: Bounded VRAM Training Defaults for RTX 4050 (6 GB)
- **Context**: WDDM desktop compositing consumes ~0.4–0.6 GB on Windows, leaving ~5.4 GB usable CUDA memory. Unbounded 4K training or SH degree 3 over 2M splats risks OOM or hardware instability.
- **Decision**: Default presets cap training max edge (`768`–`1280` px), use `packed=True`, limit `sh_degree` to `1`–`2`, enforce a single-job GPU mutex, track `torch.cuda.max_memory_allocated()`, checkpoint periodically, and catch OOM errors cleanly.

## ADR-006: Genuine Evaluation via Deterministic Held-Out Splits
- **Context**: Training-view PSNR hides overfitting, floaters, and geometric drift.
- **Decision**: Hold out every `N`-th frame (`heldout_stride`, e.g., `8`) *after* pose registration (or with fixed pose registration) strictly for evaluation, reporting PSNR, SSIM, and LPIPS (when available) alongside registration rate, reprojection error, and floater ratios.
