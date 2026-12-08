# ARCHITECTURE.md — Polycam V2 System Design

## 1. High-Level Architecture

Polycam V2 separates **orchestration & web delivery** (Python 3.14 + FastAPI + React/TypeScript/Three.js+Spark) from **CUDA Gaussian Splatting compute** (isolated Python 3.10 + PyTorch 2.4.1+cu124 + gsplat 1.5.3) and **native photogrammetry/media CLIs** (FFmpeg 8.1.3, COLMAP 4.2.1 CUDA, optional OpenMVS / SplatTransform).

```
MP4 / MOV Video
   │
   ▼
[1. Video Ingestion] ──► SHA-256 + safe local copy in storage/projects/<id>/source/
   │
   ▼
[2. Video Metadata] ──► ffprobe JSON (codec, fps, duration, rotation, dimensions)
   │
   ▼
[3. Frame Extraction] ──► High-res source PNG/JPG + optional working-scale copies + timestamps
   │
   ▼
[4. Frame Quality Analysis] ──► Sharpness (Laplacian), blur, exposure clipping, ORB overlap
   │
   ▼
[5. Keyframe Selection] ──► FrameSelector (uniform | quality_aware) + train/val split manifest
   │
   ▼
[6-7. Pose Estimation & Sparse SfM] ──► PoseEstimator (COLMAP SIFT / ALIKED+LightGlue / global_mapper)
   │                                    + registration, parallax, reprojection & jump validation
   ▼
[8. Optional Dense Geometry] ──► DepthEstimator (none | colmap_mvs | openmvs | depth_anything3_adapter)
   │
   ▼
[9. Gaussian Initialization] ──► GeometryInitializer (sparse COLMAP | dense fused + optional metric scale)
   │
   ▼
[10. Gaussian Training] ──► GaussianTrainer (gsplat 1.5.3 CUDA worker: default | absgrad | mcmc | antialiased)
   │                         + JSONL progress stream, VRAM monitoring, checkpoints, OOM handling
   ▼
[11. Reconstruction Validation] ──► ReconstructionEvaluator (held-out PSNR, SSIM, LPIPS, floater/pose audit)
   │
   ▼
[12. Asset Compression & Export] ──► AssetExporter (PLY, compressed PLY, SPZ, SOG, cameras.json, manifest)
   │
   ▼
[13. Optional Mesh Generation] ──► MeshGenerator (Open3D Poisson / TSDF / OpenMVS in shared frame -> GLB)
   │
   ▼
[14. Interactive Visualization] ──► React + Three.js + Spark SplatMesh (orbit + FPS + trajectory + mesh)
```

## 2. Standardized Dataset Format (`dataset.json`)

Every reconstruction dataset uses an explicit schema (`polycam_v2.core.contracts.ReconstructionDataset`):
- `schema_version`: `"1.0.0"`
- `dataset_id`, `video_sha256`, `created_at`
- `coordinate_convention`: `"OPENCV_COLMAP_Y_DOWN"` (`+X` right, `+Y` down, `+Z` forward; extrinsics stored as `world_to_cam` `4x4` and `cam_to_world` `4x4`)
- `scene_to_viewer_matrix`: Explicit `4x4` transform mapping reconstruction world space into Three.js viewer space (`+Y` up, gravity-aligned from camera up-vectors when available, or explicit `Rx(180°)` fallback). Applied uniformly to splats, sparse points, camera trajectory, and generated meshes.
- `scale_calibration`: `{ "is_metric": false, "scale_factor": 1.0, "method": "uncalibrated", "reference_points": null }`
- `cameras`: Mapping of `camera_id -> CameraIntrinsics` (`model`, `width`, `height`, `fx`, `fy`, `cx`, `cy`, `distortion_params`)
- `frames`: Ordered list of `FrameRecord` (`frame_id`, `index`, `timestamp_sec`, `source_image_path`, `working_image_path`, `camera_id`, `split`: `"train" | "val" | "unselected"`, `quality`: `{sharpness, exposure_clip_pct, overlap_score}`, `pose`: `{registered, world_to_cam, cam_to_world, reprojection_error_px}`, `depth_map_path`)
- `sparse_points`: `{ "count", "ply_path", "bounds_min", "bounds_max", "mean_reprojection_error_px" }`
- `spatial_blocks`: List of `SpatialBlockSpec` (`block_id`, `bounds_min`, `bounds_max`, `overlap_margin`, `frame_ids`) — initialized as a single scene block today and designed for future multi-room block partitioning.

## 3. Modular Interfaces (`src/polycam_v2/core/interfaces.py`)

All 10 required algorithm roles are formal abstract base classes with runtime registry lookup:
1. `FrameSelector`
2. `FeatureMatcher`
3. `PoseEstimator`
4. `DepthEstimator`
5. `GeometryInitializer`
6. `GaussianTrainer`
7. `ScenePartitioner`
8. `MeshGenerator`
9. `AssetExporter`
10. `ReconstructionEvaluator`

## 4. Subprocess Isolation & Worker Execution

- **Why subprocess boundary for Gaussian training?** `gsplat 1.5.3` provides prebuilt Windows CUDA wheels for Python 3.10 + `torch 2.4.1+cu124`, whereas the backend/Open3D/OpenCV stack runs on Python 3.14. Running `gsplat` via a typed JSON-config / JSON-lines stdout IPC protocol gives process isolation, instant VRAM release on job exit/cancel, crash/OOM recovery without taking down the FastAPI server, and easy replacement with another trainer binary (e.g., Brush or LichtFeld Studio) later.
- **Job Orchestration**: SQLite (`jobs.db`) + per-project/per-run JSON manifests on local filesystem, backed by a single-process background thread/process pool with a strict GPU mutex (`1` CUDA job at a time).

## 5. Coordinate System & Intrinsics Invariants

1. **Image Resizing**: Whenever an image is resized by `(sx, sy) = (new_w / old_w, new_h / old_h)`, `fx' = fx * sx`, `fy' = fy * sy`, `cx' = cx * sx`, `cy' = cy * sy` (explicitly validated by `transforms.scale_intrinsics`).
2. **COLMAP ↔ Open3D / Three.js**: COLMAP `world_to_cam` `[R|t]` uses OpenCV camera axes (`+X` right, `+Y` down, `+Z` forward). Three.js camera looks down `-Z` with `+Y` up (`cam_opencv_to_threejs = diag(1, -1, -1, 1)` on camera local axes). Scene-level `scene_to_viewer_matrix` aligns the entire world once so splats, points, cameras, and meshes remain rigidly locked together.
