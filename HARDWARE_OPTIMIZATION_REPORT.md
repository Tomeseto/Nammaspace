# HARDWARE_OPTIMIZATION_REPORT.md — NammaSpace V2 Workstation Migration & Fidelity Optimization

*Generated: 2026-12-08*

---

## 1. Verified Workstation Specifications

All specifications were verified directly on the workstation via Win32 `GetLogicalProcessorInformationEx`, `GlobalMemoryStatusEx`, `psutil`, `nvidia-smi`, PyTorch CUDA probes, and sequential NVMe I/O benchmarks:

| Component | Verified Specification |
|---|---|
| **OS** | Microsoft Windows 11 Pro (native execution; WSL2 not required) |
| **CPU** | Intel Core i9-13900K — **24 physical cores** (**8 P-cores / 16 threads** + **16 E-cores / 16 threads**), **32 logical processors** |
| **System RAM** | **63.69 GB** total physical RAM (**49.06–50.45 GB** available at audit time) |
| **GPU** | **NVIDIA GeForce RTX 4090** (Compute Capability `8.9`, Ada Lovelace, BF16 & TF32 supported, 450 W power limit) |
| **VRAM** | **24,564 MiB (23.99 GB)** total physical; **23,124 MiB (22.58 GB)** free at idle (`1,015 MiB` desktop/WDDM baseline; 31–32 °C idle) |
| **NVIDIA Driver** | `610.88` |
| **Primary Disk (`C:`)** | `WD WD_BLACK Gen4 SDCPNRY-1T00-1106` NVMe SSD — `562.26 GB` NTFS partition (**`24.51 GB` free** after purging `13.48 GB` pip HTTP cache; **`390.6 GB` unallocated** on same NVMe drive) |
| **Measured `C:` Disk I/O** | **2,600.3 MB/s** sequential read, **2,063.4 MB/s** sequential write (256 MB `fsync` benchmark) |
| **Secondary Disk (Unallocated)** | `WDC WD20EZBX-60AYRA0` SATA HDD — `1,863.0 GB` unallocated (no partition/drive letter mounted) |
| **Active Reconstruction Jobs** | None running during audit |

---

## 2. Environment Migration Results

All environments and reconstruction binaries were installed **project-locally** inside `c:\Users\student\Desktop\Nammaspace\` (all ignored by `.gitignore`) without altering Windows registry, BIOS, system drivers, or thermal controls:

| Component | Location | Verified Version & Status |
|---|---|---|
| **Backend Python `.venv`** | `.venv\Scripts\python.exe` | Python `3.14.6` — `polycam-v2` editable, `fastapi 0.165.2`, `uvicorn 0.56.0`, `opencv-python 5.1.0.95`, `open3d 0.20.0`, `scikit-image 0.26.0`, `psutil 7.2.2`, `pytest 9.2.0`, `uv 0.13.13` |
| **Isolated CUDA Splat Env** | `tools\splat-env\Scripts\python.exe` | Python `3.10.22` — `torch 2.4.1+cu124` (`cuda_available=True`, `NVIDIA GeForce RTX 4090`), `torchvision 0.19.1+cu124`, `gsplat 1.5.3+pt24cu124`, **`lpips 0.1.4`**, `scipy 1.15.3`, `numpy 1.26.4`, `plyfile 1.1.3` |
| **COLMAP (CUDA)** | `tools\colmap-cuda\bin\colmap.exe` | COLMAP `4.2.1` (Commit `bd1fcf6` with CUDA + `global_mapper`) — SHA-256 verified |
| **COLMAP Faiss Vocab Tree** | `tools\colmap-vocab\vocab_tree_faiss_flickr100K_words256K.bin` | Official COLMAP Faiss 256K vocabulary tree (`69.1 MB`) |
| **FFmpeg / FFprobe** | `tools\ffmpeg\bin\ffmpeg.exe`, `ffprobe.exe` | FFmpeg `8.1` (`win64-gpl-8.1`) with `cuda`/`cuvid`/`qsv` hwaccel support |
| **Frontend + Splat Transform** | `frontend\dist\`, `frontend\node_modules\.bin\splat-transform.cmd` | Node `v26.2.0`, React `19`, Three.js `0.187.0`, `@sparkjsdev/spark 2.4.0`, `@playcanvas/splat-transform 3.13.1` — `tsc -b && vite build` succeeded (`1.57s`) |

**Environment Findings & Fixes:**
1. **`lpips` Restored**: `lpips==0.1.4` was missing on the previous machine and is now installed and verified in `tools\splat-env`.
2. **COLMAP 4.2.1 `ALIKED` Enum & ONNX Runtime CUDA Fix**: Live verification revealed two defects in the previous `pose_estimate.py`:
   - COLMAP 4.2.1 rejects `--FeatureExtraction.type ALIKED` (`Unknown string value: ALIKED`); the valid enum is `ALIKED_N16ROT`.
   - COLMAP's bundled `onnxruntime_providers_cuda.dll` requires system CUDA 12 + cuDNN 9 + `nvrtc64_120_0.dll` on `PATH`, whereas native COLMAP SIFT GPU, SIFT GPU matching, GPU Bundle Adjustment (`--Mapper.ba_use_gpu 1`), and PatchMatch MVS use statically linked CUDA kernels directly on the RTX 4090. `pose_estimate.py` now maps `ALIKED -> ALIKED_N16ROT` and automatically checks `_onnx_cuda_provider_available()` so ONNX feature/matcher options (`ALIKED_N16ROT`, `SIFT_LIGHTGLUE`, `ALIKED_LIGHTGLUE`) cleanly run on CPU ONNX instead of crashing when system CUDA 12/cuDNN 9 DLLs are absent, while SIFT/MVS/BA run 100% on the RTX 4090 GPU.

---

## 3. Identified Previous Hardware Bottlenecks (RTX 4050 6 GB / 16 GB RAM)

| File | Previous Laptop Limitation | Workstation Resolution |
|---|---|---|
| `src/polycam_v2/config/settings.py` | Hardcoded `vram_limit_gb=5.4`, `training_resolution <= 2560`, `max_gaussians <= 5,000,000`, `max_frames <= 2000`, `iterations <= 100,000` | Dynamic `default_vram_limit_gb()` (~85% of live free VRAM), `training_resolution <= 4096`, `max_gaussians <= 12,000,000`, `max_frames <= 5000`, `iterations <= 200,000` |
| `src/polycam_v2/stages/frame_extract.py` | Single-threaded Python resize loop; re-encoded JPEG even when `max_edge <= working_max_edge`; single-mode FFmpeg | Parallel `ThreadPoolExecutor` working-frame prep; zero-loss NTFS hardlink/copy when `max_edge <= working_max_edge`; configurable `decode_mode` (`auto`/`nvdec`/`cpu`) & `max_candidate_frames` |
| `src/polycam_v2/stages/frame_quality.py` | Single-threaded OpenCV sharpness/blur/ORB/flow loop | Parallel `ThreadPoolExecutor` per-frame feature extraction and pairwise LK optical flow + ORB overlap (`10.22x` measured speedup) |
| `src/polycam_v2/stages/pose_estimate.py` | Deleted `database.db` every run; omitted `--FeatureExtraction.num_threads`, `--Mapper.num_threads`, `--Mapper.ba_use_gpu 1`; lacked missing-section temporal gap check; invalid `ALIKED` enum | Added `reuse_sfm_cache` hash key, parallel image hardlink staging, P+E thread tuning, GPU BA (`--Mapper.ba_use_gpu 1`, `--GlobalMapper.gp_use_gpu 1`), `ALIKED_N16ROT` fix, and `MISSING_RECORDING_SECTION` / `TEMPORAL_COVERAGE_GAP` gates |
| `src/polycam_v2/stages/dense_geometry.py` | Hardcoded `PatchMatchStereo.max_image_size <= 1024`, no thread/cache tuning | Configurable `dense_max_image_size` (up to `4096`), `--PatchMatchStereo.gpu_index 0`, RAM-scaled `cache_size`, thread tuning |
| `src/polycam_v2/stages/gaussian_init.py` | Hardcoded `max_init = min(max_gaussians // 2, 400_000)` | Configurable `max_init_points` (up to `6,000,000`, defaults `1.5M–2.5M` for dense init) |
| `src/polycam_v2/stages/gaussian_train.py` & `gsplat_worker.py` | Sequential `_prepare_training_views`; forced CPU float32 view RAM storage with synchronous H2D copy per step; TF32 off; no progressive resolution; no `it/s` telemetry | Parallel `_prepare_training_views`; 3-tier `uint8` caching (`gpu_uint8` / `cpu_pinned` async / `disk`); TF32 enabled; progressive resolution with exact intrinsics scaling; `iter_per_sec` telemetry; explicit fallback recording |
| `src/polycam_v2/stages/mesh_gen.py` | Capped filtered splats at `350,000` points | Scales up to `1,200,000` points when `poisson_depth >= 9` |
| `frontend/src/App.tsx` | UI inputs capped at `2048 px`, `50k iters`, `3M Gaussians`; no CPU/RAM/`it/s` telemetry | Raised UI limits to `4096 px`, `200k iters`, `12M Gaussians`; added `image_cache_mode`, `progressive_resolution`, live CPU/RAM/GPU/power/`it/s`/checkpoint HUD |
| `frontend/src/components/SplatViewer.tsx` | Default Spark desktop LoD budget (2.5M), `camera.far=500`, no trajectory playback | `lodSplatCount: 8,000,000`, `maxPagedSplats: 16,777,216`, `camera.far=2000`, DPR selector, asset format switcher, **Camera Trajectory Playback**, WebGL GPU string HUD |

**Restrictions Intentionally Retained:**
- **Single-GPU Worker Mutex** (`ThreadPoolExecutor(max_workers=1)` in `src/polycam_v2/jobs/worker.py`): Prevents competing CUDA jobs from colliding on VRAM or distorting benchmarks.
- **Process Isolation** (`python3.14` backend + `python3.10` `gsplat_worker.py` subprocess): Required because prebuilt Windows CUDA wheels for `gsplat==1.5.3+pt24cu124` target `cp310`, and isolation guarantees instant VRAM release on job completion/cancellation.
- **Safe OOM Recovery + Checkpoint Guard**: Never silently degrades quality — every OOM or VRAM guard fallback is now recorded in `TrainingMetrics.fallbacks` and `ExperimentManifest.warnings`.

---

## 4. Implemented Optimizations (File-Level Summary)

- [hardware.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/config/hardware.py): Added `HardwareProfile`, `ResourceBudget`, Win32 P-core/E-core topology detection, live `nvidia-smi` telemetry, and `compute_resource_budget()`.
- [settings.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/config/settings.py): Added dynamic hardware-scaled `vram_limit_gb`, workstation config knobs (`max_candidate_frames`, `decode_mode`, `cpu_threads`, `colmap_max_num_features`, `colmap_ba_use_gpu`, `reuse_sfm_cache`, `dense_max_image_size`, `max_init_points`, `image_cache_mode`, `enable_tf32`, `packed`, `progressive_resolution`), and dynamic scaling for `experimental_extreme`.
- [frame_extract.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/frame_extract.py): Multithreaded CPU / NVDEC decode support, parallel working-image prep, NTFS hardlink optimization when no downscale is required.
- [frame_quality.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/frame_quality.py): Thread-pool parallelized per-frame metrics and pairwise optical flow + ORB overlap.
- [keyframe_select.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/keyframe_select.py): Optical-flow viewpoint-diversity and overlap-continuity scoring inside temporal windows.
- [pose_estimate.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/pose_estimate.py): Parallel hardlink staging, SfM cache key reuse, `ALIKED_N16ROT` fix + ONNX CUDA probe, GPU BA flags, and `MISSING_RECORDING_SECTION` / `TEMPORAL_COVERAGE_GAP` validation gates.
- [dense_geometry.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/dense_geometry.py) & [gaussian_init.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/gaussian_init.py): Removed 1024 px and 400k caps; added GPU index & RAM-scaled stereo cache.
- [gaussian_train.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/gaussian_train.py) & [gsplat_worker.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/stages/gsplat_worker.py): Parallel view prep, 3-tier `uint8` caching (`gpu_uint8`, `cpu_pinned` non-blocking, `disk`), TF32, progressive training resolution with exact `scale_intrinsics` math, `iter_per_sec` telemetry, explicit fallback tracking.
- [presets.json](file:///c:/Users/student/Desktop/Nammaspace/config/presets.json): Preserved legacy presets and added `fast_preview`, `high_quality`, `max_fidelity`, and `experimental_extreme`.
- [app.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/api/app.py), [worker.py](file:///c:/Users/student/Desktop/Nammaspace/src/polycam_v2/jobs/worker.py), [App.tsx](file:///c:/Users/student/Desktop/Nammaspace/frontend/src/App.tsx), [SplatViewer.tsx](file:///c:/Users/student/Desktop/Nammaspace/frontend/src/components/SplatViewer.tsx): Full hardware telemetry, run monitoring, relaxed UI limits, 8M LoD viewer, trajectory playback.

---

## 5. Measured Benchmark Results

All benchmarks below were executed directly on this workstation (Intel i9-13900K + RTX 4090):

### 5.1 Video Decode (`F305.mov`, 180s slice @ 1080x1920 59.94 fps H.264 -> 180 frames)
| Mode | Frames | Elapsed | Throughput | Notes |
|---|---|---|---|---|
| `cpu_auto_threads` (`-threads 0`) | 180 | **6.326 s** | **28.45x realtime** | **Selected default (`decode_mode="auto"`)** |
| `cpu_16_threads` (`-threads 16`) | 180 | 6.340 s | 28.39x realtime | Near-identical to auto |
| `nvdec_cuda` (`-hwaccel cuda`) | 180 | 11.336 s | 15.88x realtime | 79% slower due to GPU->CPU PCIe download for CPU `fps`/`showinfo`/JPEG filters |

### 5.2 Frame Quality Analysis (60 synthetic `1080x1920` frames)
| Mode | Elapsed | Speedup |
|---|---|---|
| Sequential per-frame extraction baseline | 1.843 s | 1.00x |
| **Parallel `analyze_frame_quality` (incl. pairwise LK flow + ORB)** | **0.180 s** | **10.22x** |

### 5.3 COLMAP 4.2.1 Feature Extraction & Sequential Matching (16 synthetic `1080x1920` frames)
| Pipeline | Elapsed | Execution Device |
|---|---|---|
| **`SIFT` + `sequential` (GPU)** | **1.409 s** | RTX 4090 CUDA |
| `ALIKED_N16ROT` + `aliked_lightglue` | 28.087 s | CPU ONNX (system CUDA 12/cuDNN 9 DLLs absent for `onnxruntime_providers_cuda.dll`) |

### 5.4 `gsplat` 1.5.3 Training Throughput & Fidelity (24 synthetic `1080x1920` views, 600 iters, SH=2, Mip-Splatting)
| Configuration | Speed (`it/s`) | Speedup | Duration | Peak VRAM | Val PSNR | Val SSIM | Val LPIPS |
|---|---|---|---|---|---|---|---|
| `baseline_disk_fp32` (no TF32, disk load) | 29.64 | 1.00x | 20.24 s | 775.8 MB | 21.2068 | 0.9598 | 0.1704 |
| `cpu_pinned_tf32` (pinned `uint8` + async H2D + TF32) | 83.62 | 2.82x | 7.18 s | 775.8 MB | 21.2067 | 0.9598 | 0.1704 |
| **`gpu_uint8_tf32_packed`** (`uint8` GPU cache + TF32) | **84.94** | **2.87x** | **7.06 s** | 907.2 MB | **21.3666** | **0.9605** | **0.1692** |
| `gpu_uint8_tf32_unpacked` | 86.53 | 2.92x | 6.93 s | 906.9 MB | 21.2065 | 0.9598 | 0.1703 |
| `gpu_uint8_tf32_progressive` (`[0.5, 0.75, 1.0]`) | **104.72** | **3.53x** | **5.73 s** | 908.1 MB | 21.1345 | 0.9588 | **0.1681** |

*Observation:* Caching `uint8` images on GPU (`gpu_uint8`) + TF32 yields a **2.87x** speedup over disk streaming with **identical or slightly improved validation PSNR/SSIM/LPIPS**. Progressive resolution adds another **+23%** throughput (`104.72 it/s`) with slightly better LPIPS (`0.1681`) and `-0.23 dB` short-run PSNR; therefore fixed native resolution remains the default for `max_fidelity`, while `progressive_resolution` is opt-in (`experimental_extreme` / `--progressive-resolution`).

---

## 6. Supported Reconstruction Presets

| Preset | Resolution (Max Edge) | Iterations | Max Gaussians | Features / Matcher | SH | Dense MVS / Mesh | Purpose |
|---|---|---|---|---|---|---|---|
| `fast` | 768 px | 3,000 | 400,000 | SIFT / sequential | 1 | Off / Off | Legacy quick smoke test |
| `balanced` | 1024 px | 7,000 | 900,000 | SIFT / sequential | 1 | Off / Poisson d=8 | Legacy default room preset |
| `quality` | 1280 px | 15,000 | 1,400,000 | ALIKED / LightGlue | 2 | Off / Poisson d=8 | Legacy higher-detail preset |
| `mcmc_budget` | 1024 px | 10,000 | 800,000 | SIFT / sequential | 1 | Off / Poisson d=8 | Strict MCMC Gaussian cap |
| **`fast_preview`** | 1280 px | 10,000 | 1,200,000 | SIFT / sequential+loop | 1 | Off / Off | Rapid pose/coverage check |
| **`high_quality`** | 1920 px | 35,000 | 3,500,000 | SIFT / sequential+loop | 2 | Off (opt) / Poisson d=9 | High-detail indoor scan |
| **`max_fidelity`** | Up to 3840 px (native bounded) | 60,000 | 6,000,000 | SIFT / sequential+loop | 3 | COLMAP MVS (1920px) / Poisson d=10 | Maximum photorealistic quality |
| **`max_fidelity_10gb`** | 1920 px (native 1080p) | 45,000 | 4,000,000 | SIFT / sequential+loop | 3 | COLMAP MVS (160 views @ 960px, auto-cleaned) / Poisson d=9 | Storage-lean high fidelity (`<= 10 GB` disk) |
| **`experimental_extreme`** | Dynamic (up to 3840 px) | 75,000 | Dynamic (up to 8,000,000) | SIFT / sequential+loop | 3 | COLMAP MVS (2048px) / Poisson d=10 | Progressive res + max budget |

---

## 7. Safe Maximum VRAM & RAM Budgets

- **Safe VRAM Budget**: **`19.19 GB`** (computed dynamically as `85%` of `22.58 GB` currently free VRAM, leaving `~3.4 GB` headroom for WDDM desktop compositing, CUDA driver context, densification allocation spikes, and Adam optimizer states).
  - For `900` views at `1080x1920` `uint8` (`5.2 GB`), `gpu_uint8` fits comfortably inside the `min(free_vram * 0.28, 6.0 GB)` cache cap, or drops cleanly to `cpu_pinned` (~`5.2 GB` of `49 GB` free RAM) if > `6 GB`.
- **Safe Working RAM Budget**: **`41.7–52.0 GB`** (computed dynamically as `~85%` of currently available physical RAM, capped at `52.0 GB` on `64 GB` systems to prevent Windows pagefile thrashing).

---

## 8. Future Dense Depth & AI Pose Evaluation (Feasibility Audit)

| Candidate | Role | License | Expected VRAM (RTX 4090) | Feasibility & Benefit |
|---|---|---|---|---|
| **COLMAP PatchMatch MVS** *(Verified)* | Geometric MVS depth + fusion | **BSD-3-Clause** | 2–6 GB | **Included & Ready** (`--enable-dense`). Produces measured multi-view geometric point clouds up to 1920–2048 px. |
| **Depth Anything 3 (DA3)** | Monocular / multi-view depth | Split (**Apache-2.0** Small/Base; NC Giant) | ~4–8 GB | **High Feasibility**: Best commercial-safe candidate for low-texture walls/floors via `DepthEstimator` interface. |
| **MoGe-2** | Metric monocular pointmap & normals | CC-BY 4.0 / Check variant | ~8–12 GB | **Feasible**: Strong normal priors for flat walls/floors, requires verification of non-commercial clauses per checkpoint. |
| **Video Depth Anything** | Temporally consistent video depth | Split (Small Apache-2.0 / Large NC) | ~8–16 GB | **Feasible**: Useful for long handheld walkthroughs if depth-supervised 3DGS loss is added later. |
| **VGGT / VGGT-SLAM** | Feed-forward multi-view geometry | Mixed / Research-gated weights | 16–24+ GB | **Feasible on 24 GB RTX 4090** (unlike 6 GB laptop) for 30–100 frame sub-blocks; keep opt-in due to licensing. |
| **MASt3R / MASt3R-SLAM** | Dense pointmap + pose SLAM | **CC-BY-NC 4.0 (Non-commercial)** | 10–18 GB | **Research-Only**: Fits on 24 GB RTX 4090; keep strictly isolated/opt-in due to non-commercial license. |

*Policy Note:* AI-estimated depth/geometry must always be labeled as a learned prior and never misrepresented as measured SfM/MVS ground truth.

---

## 9. Source Video Inspection (`F305.mov`) & Recommended Launch Configuration

### 9.1 Actual `ffprobe` Metadata for `F305.mov`
- **File**: `c:\Users\student\Desktop\Nammaspace\F305.mov` (`4,084,725,706` bytes = **3.80 GiB**)
- **Device**: Apple **iPhone 15 Plus** (`iOS 26.7.2`)
- **Codec**: **H.264 / AVC (`h264`, High profile, `yuv420p`, 8-bit)** — *not 4K, not HEVC*
- **Coded Resolution / Rotation**: `1920x1080`, Display Matrix rotation `-90°` -> **Vertical Portrait `1080x1920`**
- **Frame Rate**: `59.94 fps` (`r_frame_rate = 60000/1001`, `avg_frame_rate = 4154000/69307`, `83,080` frames)
- **Duration**: **`1,386.14 s` (23 minutes 6 seconds)**, `23.32 Mbps` video bitrate

### 9.2 Recommended Maximum-Fidelity Configuration for `F305.mov`
Because `F305.mov` is a **23-minute** `1080x1920` recording (not a short 4K clip):
- **Native training resolution**: `1920` px longest edge (`1080x1920` — 100% native pixels; zero upscaling).
- **Frame extraction & Keyframe selection**: Extract candidate pool at `1.5 fps` (`--max-candidate-frames 2200`, `--target-fps 1.5`) and select **`900` keyframes** (`--max-frames 900`) via `quality_aware` (approx. 1 keyframe every 1.54 s, maintaining continuous visual overlap over 23 minutes).
- **Pose Estimation & Matching**: `SIFT` (`--colmap-max-num-features 16384`) + `sequential` (`--loop-closure-overlap 18`) with COLMAP's 256K Faiss vocabulary tree loop detection (`period=3`) + GPU Bundle Adjustment (`ba_global_max_iterations=60`). *(Exhaustive matching over 900 frames = 404k pairs and is unnecessary.)*
- **Dense Initialization**: COLMAP PatchMatch MVS (`--enable-dense --dense-max-image-size 1920 --geometry-initializer dense_fused`, `max_init_points=2,000,000`).
- **Gaussian Training**: `gsplat` `DefaultStrategy` + `absgrad=True` (AbsGS) + `antialiased=True` (Mip-Splatting), `sh_degree=3`, `iterations=60000`, `max_gaussians=6000000`, `image_cache_mode="auto"` (`gpu_uint8` / `cpu_pinned`), `enable_tf32=True`, `checkpoint_every=10000`.
- **Evaluation & Mesh**: Held-out stride `15` (~60 validation views) for PSNR/SSIM/LPIPS + Open3D Poisson mesh (`poisson_depth=10`).

### 9.3 Estimated Storage Requirements (Including `<= 10 GB` Mode)
After purging `13.48 GB` of disposable pip download cache (`C:\Users\student\AppData\Local\pip\Cache`), `C:\` now has **`24.51 GB` free**.

| Artifact Group | Unbounded `max_fidelity` | Storage-Lean `max_fidelity_10gb` (`--max-storage-gb 10`) |
|---|---|---|
| Staged Video | `3.80 GB` (`copy_source_video=True`) | **`0.00 GB`** (hashes `F305.mov` in place) |
| Extracted Frames | `~0.65 GB` | **`~0.42 GB` peak → `~0.23 GB`** (unselected pruned) |
| COLMAP SfM (`database.db` + sparse) | `~1.20 GB` | **`~1.00 GB`** |
| COLMAP Dense MVS (`stereo/` + `fused.ply`) | `~25–38 GB` | **`~1.87 GB` peak → `~0.15 GB`** (`160` views @ `960px`, `stereo/` auto-deleted) |
| Training (`prepared_views`, checkpoints, exports) | `~10–14 GB` | **`~2.5 GB` peak → `~1.3 GB`** (1 rolling ckpt, cleaned after export, hardlinked PLY) |
| **Total Peak Working Storage** | **`~42–58 GB`** | **`~4.5–5.5 GB` peak (`~2.4 GB` final)** — fits inside **`10 GB`** on `C:`! |

### 9.4 Exact Reconstruction Launch Command (`<= 10 GB` Storage Mode — Ready When Authorized)
Recommended **`<= 10 GB` Storage-Lean High/Max Fidelity** CLI command (runs cleanly within the `24.51 GB` free on `C:`):
```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py `
  --video F305.mov `
  --project-id f305_full `
  --preset max_fidelity_10gb
```
*(Or, if you mount the unallocated `390.6 GB` NVMe partition as `D:\` and want the unbounded `6M` Gaussian / `1920px` MVS run:)*
```powershell
.\.venv\Scripts\python.exe scripts/run_pipeline.py `
  --video F305.mov `
  --project-id f305_full `
  --preset max_fidelity `
  --no-copy-video `
  --target-fps 1.5 `
  --max-candidate-frames 2200 `
  --max-frames 900 `
  --working-max-edge 1920 `
  --resolution 1920 `
  --loop-closure-overlap 18 `
  --colmap-max-num-features 16384 `
  --iterations 60000 `
  --max-gaussians 6000000 `
  --sh-degree 3 `
  --absgrad `
  --antialiased `
  --enable-dense `
  --dense-max-image-size 1920 `
  --geometry-initializer dense_fused `
  --poisson-depth 10 `
  --checkpoint-every 10000 `
  --storage-dir D:\PolycamV2\storage
```

---

## 10. Test Results & Remaining Risks

- **Automated Test Suite**: `.\.venv\Scripts\python.exe -m pytest -v` — **18/18 passed** in `19.02s` (including live RTX 4090 CUDA checkpoint/resume, progressive resolution + `gpu_uint8` cache, API health telemetry, temporal pose gap rejection, and unit tests).
- **Frontend Production Build**: `cd frontend && npm run build` (`tsc -b && vite build`) — **passed** in `1.57s`.
- **Remaining Risks / Unverified Assumptions**:
  1. **Free Disk Space on `C:` (`12.29 GB`)**: Insufficient for a full 23-minute `F305.mov` run until the unallocated NVMe (`390.6 GB`) or HDD (`1,863 GB`) partition is mounted or space is freed.
  2. **23-Minute Single-Component SfM Continuity**: `F305.mov` is 1,386s long; indoor lighting changes, fast turns, or blank walls could split SfM into multiple components. Running `fast_preview` or monitoring `pose_estimate` registration ratio (`min_registered_ratio`) is recommended before committing to 60k iterations + dense MVS.
  3. **ONNX Runtime CUDA Provider (`ALIKED_N16ROT` / `LightGlue`)**: Currently executes on CPU ONNX (~28s for 16 frames) because system CUDA 12 + cuDNN 9 DLLs (`nvrtc64_120_0.dll`, `cudnn64_9.dll`) are not installed system-wide; native CUDA `SIFT` + Faiss `vocab_tree` runs fully on RTX 4090 (`1.41s` for 16 frames).
  4. **Interactive Browser WebGL Inspection**: The built React + Spark viewer compiled cleanly; live WebGL FPS on RTX 4090 awaits interactive browser launch after a full scene is reconstructed.
