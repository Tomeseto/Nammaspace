# KNOWN_ISSUES.md — Current Limitations & Defects

## Verification Gaps
- **Live Browser DevTools Automation**: Automated `chrome_devtools` MCP inspection of `http://127.0.0.1:8000` could not attach because host Google Chrome did not have remote debugging (`chrome://inspect/#remote-debugging` / `DevToolsActivePort`) active. TypeScript compilation and Vite production bundling (`npm run build`) succeeded, and the Spark/Three.js viewer code awaits interactive browser verification by the user.
- **LPIPS Perceptual Metric**: `lpips` is listed in `requirements-splat.txt` but not currently installed inside the active Python 3.10 `splat-env`, so `lpips_mean` is reported as `null` with an explicit warning until installed.
- **SOG Format Export**: `@playcanvas/splat-transform` (`v3.13.1`) exports `.spz` cleanly; `.sog` WebGPU/CPU compression was not exercised in the end-to-end runs (default presets export `.ply`, `.compressed.ply`, and `.spz`).

## Environment & Hardware Constraints
- **No C++ Compiler (`cl.exe`) or System CUDA Toolkit (`nvcc`)**: Custom CUDA extensions (`diff-gaussian-rasterization`, Inria forks, `simple-knn`) cannot be compiled on this machine; all training uses prebuilt `gsplat==1.5.3+pt24cu124` wheels in Python 3.10.
- **6 GB VRAM Ceiling (RTX 4050 Laptop)**: WDDM desktop compositing leaves ~5.4 GB usable CUDA memory. Training presets cap max image edge (`768`–`1280` px) and SH degree (`1`–`2`).

## Reconstruction Limitations
- **Reflective / Textureless Indoor Surfaces**: On `arkit_41069048.mov` (reflective bathroom tiles + glass partition), COLMAP SIFT registered `49/90` frames (`54.4%`, 2 sub-models), and held-out renders show translucent haze/streaks over glossy tiles and glass.
- **HTTP Keep-Alive Polling Race on Long Runs**: Long single-connection polling loops in `httpx` hit Uvicorn's default 5s HTTP/1.1 keep-alive timeout once during the 289s `.mov` run (the pipeline itself completed cleanly; the frontend uses fresh periodic fetches / SSE).
- **Monocular Scale Ambiguity**: Monocular SfM scale is arbitrary unless calibrated via `POST /api/runs/{run_id}/calibrate-scale`.
- **Optional Adapters Deferred**: Heavy AI pose/depth models (`VGGT`, `MASt3R`, `Depth Anything 3`) and `OpenMVS` (`AGPL-3.0`) are supported architecturally via `core/interfaces.py` (`PoseEstimator`, `DepthEstimator`, `MeshGenerator`) rather than bundled.
