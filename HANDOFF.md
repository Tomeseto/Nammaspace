# HANDOFF.md — Session Continuation Context

*Updated at Phase 7 completion — 2026-12-08.*

## 1. Current Project State
Polycam V2 is implemented end-to-end across all 14 reconstruction stages, SQLite + FastAPI backend, GPU-locked local worker, React/TypeScript + Three.js/Spark 3D viewer, experiment tracking/comparison suite, and automated `pytest` tests.

Both a 61-frame `tum_fr3_office` sequence (muxed `.mp4`) and an unmodified 280.7 MB handheld iPad Pro HEVC `.mov` video (`arkit_41069048.mov`) successfully completed the full reconstruction pipeline on the local RTX 4050 Laptop GPU.

## 2. Exact Working Commands
```powershell
# Verify tools & storage configuration
python scripts/setup_tools.py --check

# Run automated test suite (13 tests, including live CUDA checkpoint/resume)
pytest -v

# Build React + TypeScript + Spark frontend
cd frontend
npm run build
cd ..

# Run CLI reconstruction pipeline
python scripts/run_pipeline.py --video path/to/video.mp4 --project-id my-room --preset balanced

# Clone SfM dataset into a new run for controlled training ablations
python scripts/run_pipeline.py --project-id my-room --source-run-id run_base --run-id run_absgs --start-stage gaussian_init --absgrad --antialiased

# Compare recorded experiments
python scripts/compare_runs.py <exp_id_1> <exp_id_2>

# Start full web application (FastAPI + built React/Spark UI)
python scripts/run_server.py --host 127.0.0.1 --port 8000
```

## 3. Verified Environment & Dependency Versions
- **OS**: Windows 11 (native)
- **Hardware**: Intel Core i7-13620H (10C/16T), 15.64 GB RAM, NVIDIA GeForce RTX 4050 Laptop GPU (6140 MiB VRAM), Driver 621.47 (CUDA 13.5 UMD), 81.99 GB free disk (before local sample/runs)
- **Backend Python**: 3.14.6 (`fastapi 0.141.1`, `uvicorn 0.52.4`, `pydantic 2.13.4`, `opencv-python 5.0.0.93`, `open3d 0.20.0`, `numpy 2.4.4`, `scipy 1.17.1`, `scikit-image 0.26.0`, `pytest 9.1.1`)
- **Isolated CUDA Splat Python**: 3.10.19 (`torch 2.4.1+cu124`, `gsplat 1.5.3+pt24cu124`, `scipy 1.15.3`, `numpy 1.26.4`, `plyfile 1.1.3`)
- **External Tools**: FFmpeg `n8.1.3-18-g46d899d7a0`, COLMAP `4.2.1` CUDA (with `global_mapper` and ONNX ALIKED/LightGlue), `@playcanvas/splat-transform v3.13.1`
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
