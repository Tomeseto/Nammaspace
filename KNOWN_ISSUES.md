# KNOWN_ISSUES.md — Current Limitations & Defects

## Verification Gaps
- **Live Browser DevTools Automation**: TypeScript compilation and Vite production bundling (`npm run build`) succeeded, and interactive Chrome WebGL verification of large scenes on the RTX 4090 awaits the first full reconstruction run.
- **SOG Format Export**: `@playcanvas/splat-transform` (`v3.13.1`) exports `.spz` cleanly; `.sog` WebGPU/CPU compression was not exercised in the end-to-end runs (default presets export `.ply`, `.compressed.ply`, and `.spz`).

## Environment & Hardware Constraints
- **Limited Free Disk Space on `C:` (`24.51 GB` free)**: After purging `13.48 GB` of disposable pip cache, `C:` fits the storage-lean `max_fidelity_10gb` preset (`~4.5–5.5 GB` peak disk), while the unbounded `max_fidelity` preset (`~42–58 GB` with full-res dense MVS) requires mounting the unallocated `390.6 GB` NVMe partition (`--storage-dir D:\PolycamV2\storage`).
- **COLMAP ONNX CUDA Provider (`ALIKED_N16ROT` / `LightGlue`)**: COLMAP 4.2.1's `onnxruntime_providers_cuda.dll` requires system CUDA 12 + cuDNN 9 + `nvrtc64_120_0.dll` on `PATH`; without those, `pose_estimate.py` automatically runs ONNX options on CPU while keeping native CUDA `SIFT`, SIFT matching, GPU Bundle Adjustment, and PatchMatch MVS on the RTX 4090.
- **System CUDA Toolkit (`nvcc`)**: Not installed system-wide; all training uses prebuilt `gsplat==1.5.3+pt24cu124` wheels in isolated `tools/splat-env` (Python 3.10).

## Reconstruction Limitations
- **Reflective / Textureless Indoor Surfaces**: On `arkit_41069048.mov` (reflective bathroom tiles + glass partition), COLMAP SIFT registered `49/90` frames (`54.4%`, 2 sub-models), and held-out renders show translucent haze/streaks over glossy tiles and glass.
- **HTTP Keep-Alive Polling Race on Long Runs**: Long single-connection polling loops in `httpx` hit Uvicorn's default 5s HTTP/1.1 keep-alive timeout once during the 289s `.mov` run (the pipeline itself completed cleanly; the frontend uses fresh periodic fetches / SSE).
- **Monocular Scale Ambiguity**: Monocular SfM scale is arbitrary unless calibrated via `POST /api/runs/{run_id}/calibrate-scale`.
- **Optional Adapters Deferred**: Heavy AI pose/depth models (`VGGT`, `MASt3R`, `Depth Anything 3`) and `OpenMVS` (`AGPL-3.0`) are supported architecturally via `core/interfaces.py` (`PoseEstimator`, `DepthEstimator`, `MeshGenerator`) rather than bundled.
