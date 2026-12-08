# HANDOFF.md — Session Continuation Context

*Updated at Phase 8 workstation migration completion — 2026-12-08.*

## 1. Current Project State
Polycam V2 is migrated and optimized for the RTX 4090 workstation (Intel Core i9-13900K, 64 GB RAM, NVIDIA GeForce RTX 4090 ~22.6 GB free VRAM) across all 14 reconstruction stages, SQLite + FastAPI backend, GPU-locked local worker, React/TypeScript + Three.js/Spark 3D viewer, and automated `pytest` tests (18/18 passing).

Source video `F305.mov` (`3.80 GiB`, `1080x1920` portrait H.264 @ `59.94 fps`, `1386.14 s` / 23m06s, iPhone 15 Plus) has been inspected and a dedicated `max_fidelity` launch configuration is documented in `HARDWARE_OPTIMIZATION_REPORT.md`.

## 2. Exact Working Commands
```powershell
# Verify tools & storage configuration
.\.venv\Scripts\python.exe scripts/setup_tools.py --check

# Run automated test suite (18 tests, including live RTX 4090 GPU & progressive resolution)
.\.venv\Scripts\python.exe -m pytest -v

# Build React + TypeScript + Spark frontend
cd frontend
npm run build
cd ..

# Start full web application (FastAPI + built React/Spark UI)
.\.venv\Scripts\python.exe scripts/run_server.py --host 127.0.0.1 --port 8000

# Compare recorded experiments
.\.venv\Scripts\python.exe scripts/compare_runs.py <exp_id_1> <exp_id_2>
```

## 3. Verified Workstation Environment & Dependency Versions
- **OS**: Windows 11 Pro (native)
- **Hardware**: Intel Core i9-13900K (8 P-cores/16T + 16 E-cores/16T = 24C/32T), 63.69 GB RAM (~49 GB free), NVIDIA GeForce RTX 4090 (23.99 GB total / 22.58 GB free VRAM), Driver 610.88, NVMe `C:` (`24.51 GB` free after purging pip cache; `390.6 GB` unallocated on Disk 1 + `1,863 GB` unallocated on Disk 0)
- **Backend Python (`.venv`)**: 3.14.6 (`fastapi 0.165.2`, `uvicorn 0.56.0`, `pydantic 2.14.4`, `opencv-python 5.1.0.95`, `open3d 0.20.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-image 0.26.0`, `psutil 7.2.2`, `pytest 9.2.0`, `uv 0.13.13`)
- **Isolated CUDA Splat Python (`tools/splat-env`)**: 3.10.22 (`torch 2.4.1+cu124`, `torchvision 0.19.1+cu124`, `gsplat 1.5.3+pt24cu124`, `lpips 0.1.4`, `scipy 1.15.3`, `numpy 1.26.4`, `plyfile 1.1.3`)
- **External Tools**: FFmpeg `8.1` (`tools/ffmpeg/bin/`), COLMAP `4.2.1` CUDA (`tools/colmap-cuda/bin/`, with `global_mapper` and 256K Faiss vocab tree in `tools/colmap-vocab/`), `@playcanvas/splat-transform 3.13.1`
- **Frontend**: Node `v26.2.0`, `react ^19.0.0`, `three ^0.187.0`, `@sparkjsdev/spark ^2.4.0`, `vite ^6.0.0`, `typescript ^5.7.2`

## 4. Implemented Features
- **Modular Core (`src/polycam_v2/core/`)**: Standardized `ReconstructionDataset` contract (`dataset.json`), explicit `OPENCV_COLMAP_Y_DOWN` ↔ `THREEJS_Y_UP` transforms + intrinsics resize scaling + `scene_to_viewer_matrix`, and all 10 ABC interfaces (`FrameSelector`, `FeatureMatcher`, `PoseEstimator`, `DepthEstimator`, `GeometryInitializer`, `GaussianTrainer`, `ScenePartitioner`, `MeshGenerator`, `AssetExporter`, `ReconstructionEvaluator`).
- **Pipeline Stages (`src/polycam_v2/stages/`)**:
  - MP4/MOV ingestion & SHA-256 (`video_ingest.py`)
  - `ffprobe` metadata & orientation extraction (`video_metadata.py`)
  - FFmpeg frame extraction preserving full-res source + working-scale copies + timestamps (`frame_extract.py`)
  - Laplacian sharpness, motion blur, exposure clipping, duplicate & optical-flow/ORB overlap metrics (`frame_quality.py`)
  - `uniform` & `quality_aware` keyframe selectors + deterministic held-out split (`keyframe_select.py`)
  - COLMAP binary/text IO + `SIFT`/`ALIKED`, `sequential`/`vocab_tree`/`exhaustive`/`LightGlue`, `mapper`/`global_mapper` + registration/parallax/reprojection/jump validation (`colmap_io.py`, `pose_estimate.py`)
  - Optional `COLMAP MVS` dense adapter (`dense_geometry.py`)
  - Sparse/dense PLY geometry initialization + metric scale calibration (`gaussian_init.py`, `calibration.py`)
  - Isolated CUDA `gsplat_worker.py` + `GsplatTrainer` with `DefaultStrategy`, `AbsGS`, `MCMCStrategy`, `Mip-Splatting`, periodic checkpoints, resume, VRAM guard, and OOM retry (`gaussian_train.py`, `gsplat_worker.py`)
  - Held-out PSNR/SSIM/LPIPS + floater/scale audit (`validation.py`)
  - Open3D Poisson mesh + RANSAC floor detection -> canonical `.ply` & viewer-aligned `.glb` (`mesh_gen.py`)
  - `.ply`, `.compressed.ply`, `.spz`, `.sog`, `cameras.json`, `sparse_points_viewer.json`, `viewer_manifest.json` (`export.py`)
  - Single-block & spatial-grid partitioner (`spatial.py`)
- **Backend & Worker (`src/polycam_v2/jobs/`, `src/polycam_v2/api/`)**: SQLite WAL project/run store, GPU-locked single-worker queue with cancel/resume/SSE/logs, path-traversal-guarded asset serving.
- **Frontend (`frontend/src/`)**: Project dashboard, MP4/MOV upload with progress, full configuration form, live stage/VRAM/iteration monitor, Three.js + Spark `SplatMesh` 3D viewer (Orbit + WASD FPS + overlays + HUD telemetry + downloads), Experiments comparison & Capture Guide.

## 5. Relevant File Locations
- Code: `C:\Users\Tanmay\OneDrive\Desktop\NammaspaceV2\src\polycam_v2\`
- Frontend: `C:\Users\Tanmay\OneDrive\Desktop\NammaspaceV2\frontend\`
- Tests: `C:\Users\Tanmay\OneDrive\Desktop\NammaspaceV2\tests\`
- Runtime Storage (outside Git/OneDrive): `C:\Users\Tanmay\AppData\Local\PolycamV2\storage\`
  - Sample `.mov` video: `C:\Users\Tanmay\AppData\Local\PolycamV2\storage\sample_videos\arkit_41069048.mov`
  - Completed `.mov` reconstruction: `proj_d6efd2175c / run_9360e294` (`exp_20261208_9dd6467a`)

## 6. Incomplete / Next Steps
1. Open `http://127.0.0.1:8000` in Chrome (or enable `chrome://inspect/#remote-debugging` for automated browser tests) and visually inspect `ARKit Bathroom 41069048` inside the 3D Viewer.
2. Optionally benchmark `ALIKED + LightGlue` (`--feature-type ALIKED --matcher-type aliked_lightglue`) and `global_mapper` (`--mapper-type global`) on `arkit_41069048.mov` to improve registration above 54.4% on reflective tiles.
3. Optionally install `lpips` inside `splat-env` (`pip install lpips`) for perceptual LPIPS scoring.
4. Integrate an Apache-2.0 Depth Anything 3 (`Small`/`Base`) adapter under `dense_geometry.py` for low-texture walls/floors.
5. Note: Workspace `NammaspaceV2` does not have `.git` initialized or any remote pushed yet (awaiting explicit user instruction before `git init` / commit / push).
