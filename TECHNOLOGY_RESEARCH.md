# TECHNOLOGY_RESEARCH.md — Candidate Technology Audit

Evaluated against the target hardware (**Windows 11, i7-13620H, RTX 4050 6 GB VRAM, 16 GB RAM, no MSVC compiler / system CUDA toolkit installed**) and licensing clarity (distinguishing permissive commercial-ready components from research-only components).

## 1. Video Processing
| Candidate | Role | License | Windows Native | Hardware Notes | Verdict |
|---|---|---|---|---|---|
| **FFmpeg 8.1.3** | Probe + frame extraction | GPL-3.0 (full binary) / LGPL-2.1 (core) | Yes (CLI binary verified) | CPU / NVDEC | **Selected (Baseline)** — Unmodified external CLI subprocess |
| **OpenCV 5.0** | Quality metrics, ORB/flow overlap | Apache-2.0 | Yes (`pip` wheel verified) | CPU | **Selected (Baseline)** — Fast frame quality & keyframe selection |
| **PyAV** | In-process frame decode | BSD-3-Clause | Yes (pip wheels) | CPU | Optional alternative adapter later |
| **CoTracker** | Dense point tracking | **CC-BY-NC 4.0 (Non-commercial)** | Yes (PyTorch CUDA) | ~4–8 GB VRAM | **Deferred (Research-only)** — Non-commercial license |
| **SAM 2** | Semantic/dynamic object masking | Apache-2.0 | Yes (PyTorch CUDA) | ~4–8 GB VRAM | **Future Option** — Useful for masking dynamic people/mirrors |

## 2. Camera Pose Estimation & Feature Matching
| Candidate | Role | License | Windows Native | Hardware Notes | Verdict |
|---|---|---|---|---|---|
| **COLMAP 4.2.1 (CUDA)** | Incremental SfM + SIFT + `global_mapper` (GLOMAP) + ONNX ALIKED/LightGlue | **BSD-3-Clause** (LightGlue ONNX: Apache-2.0, ALIKED: BSD-3-Clause) | Yes (verified on RTX 4050) | 1–3 GB VRAM | **Selected (Baseline + Phase 6)** — Permissive, CUDA-accelerated, includes SIFT, ALIKED+LightGlue, and global SfM |
| **GLOMAP (`global_mapper`)** | Global SfM (now built into COLMAP 4.2.1) | **BSD-3-Clause** | Yes (verified in COLMAP 4.2.1) | CPU/GPU | **Selected (Selectable Backend)** — Fast global SfM option |
| **HLoc** | Python localization toolbox | Apache-2.0 | Partial (WSL2 recommended for some dependencies) | GPU | **Not needed initially** — COLMAP 4.2.1 natively executes ALIKED + LightGlue ONNX |
| **RoMa** | Dense feature matching | Research / Check repo | PyTorch CUDA | High VRAM (8–16 GB) | **Deferred** — Heavy for 6 GB VRAM |

## 3. AI-Assisted Reconstruction & Depth
| Candidate | Role | License | Windows Native | VRAM Floor | Verdict |
|---|---|---|---|---|---|
| **VGGT / VGGT-SLAM** | Feed-forward multi-view geometry | Mixed / Non-commercial research weights | PyTorch CUDA | **16–24+ GB** | **Deferred (Adapter interface ready)** — Exceeds 6 GB VRAM; gated weights |
| **MASt3R / MASt3R-SLAM** | Dense pointmap SLAM | **CC-BY-NC 4.0 (Non-commercial)** | PyTorch CUDA | **8–16+ GB** | **Deferred (Research-only)** — Non-commercial + >6 GB VRAM |
| **MapAnything** | Universal feed-forward 3D | Dual (Apache-2.0 / CC-BY-NC) | PyTorch CUDA | **12–16+ GB** | **Deferred** — Exceeds 6 GB VRAM |
| **Depth Anything 3 (DA3)** | Monocular / streaming depth | Split (**Apache-2.0** Small/Base; NC Giant) | PyTorch CUDA | ~8 GB (Small fits ~4–6 GB at reduced res) | **Future Optional Adapter** — Cleanest candidate for dense depth prior |
| **Video Depth Anything** | Temporally consistent video depth | Split (Small Apache-2.0 / Large NC) | PyTorch CUDA | 8–16 GB | **Future Optional Adapter** |
| **MoGe-2** | Monocular metric geometry | Open (CC-BY 4.0 variants) | PyTorch CUDA | 8–12 GB | **Future Optional Adapter** |

## 4. Gaussian Splatting Engines & Fidelity Strategies
| Candidate | Role | License | Windows Native | Hardware Notes | Verdict |
|---|---|---|---|---|---|
| **gsplat 1.5.3+pt24cu124** | Differentiable GS rasterizer & strategies | **Apache-2.0** | **Yes (Prebuilt wheel verified on RTX 4050; no MSVC/nvcc needed)** | ~2–5 GB VRAM (configurable) | **Selected (Primary Engine)** — Commercial-friendly, prebuilt CUDA, natively includes `DefaultStrategy`, `MCMCStrategy`, `absgrad` (AbsGS), `antialiased` (Mip-Splatting), `2DGS`, and `3DGUT` |
| **Nerfstudio Splatfacto** | Full framework wrapper over gsplat | Apache-2.0 | Requires extra heavy deps & compiler for some tools | 6–8+ GB | **Not selected** — Using `gsplat` directly gives smaller footprint & tighter 6 GB VRAM control |
| **LichtFeld Studio** | Standalone desktop GS app | **GPLv3** | Yes | CUDA | Optional future external trainer adapter |
| **Brush** | Cross-platform WebGPU GS trainer | Apache-2.0 | Yes | WebGPU | Interesting future non-CUDA fallback |
| **OpenSplat** | C++ 3DGS CLI | **AGPL-3.0** | Requires MSVC/LibTorch build | CUDA | **Not selected** — AGPL copyleft + no prebuilt Windows advantage over gsplat |
| **LongSplat** | Unposed long-video 3DGS | Academic / Research | PyTorch CUDA | High VRAM | **Deferred** |
| **Original Inria 3DGS / AbsGS / Mip-Splatting / SuGaR / Scaffold-GS / VastGaussian / Hierarchical / Octree-GS / MILo repos** | Research implementations | **Inria Non-Commercial Research License** (except **3DGUT** which is Apache-2.0 in gsplat/NVIDIA) | Usually requires `nvcc` + MSVC compilation | Varies | **Avoid Inria rasterizer**; instead use **gsplat's Apache-2.0 implementations** of AbsGS (`absgrad=True`), Mip-Splatting (`antialiased=True`), 2DGS, and 3DGUT (`with_ut=True`)! |

## 5. Mesh & Geometry
| Candidate | Role | License | Windows Native | Verdict |
|---|---|---|---|---|
| **Open3D 0.20.0** | Point cloud processing, RANSAC planes, Poisson & TSDF mesh | **MIT** | Yes (verified in Python 3.14) | **Selected (Baseline Mesh & Geometry)** |
| **COLMAP MVS** (`patch_match_stereo` + `stereo_fusion`) | Dense depth & point cloud fusion | **BSD-3-Clause** | Yes (in COLMAP 4.2.1 CUDA) | **Selected (Optional Dense Geometry)** |
| **OpenMVS 2.4.0** | Dense mesh & texture reconstruction | **AGPL-3.0** | Yes (unmodified external CLI) | **Optional External Adapter** (strictly isolated CLI due to AGPL-3.0) |

## 6. Web Rendering & Asset Formats
| Candidate | Role | License | Verdict |
|---|---|---|---|
| **Three.js 0.187.0** | WebGL/WebGPU 3D scene graph, meshes, point clouds, cameras | **MIT** | **Selected** |
| **Spark (`@sparkjsdev/spark` 2.4.0)** | High-performance Three.js Gaussian Splat renderer (`SplatMesh`) | **MIT** | **Selected** — Renders `.ply`, compressed `.ply`, `.spz`, `.sog` natively inside Three.js alongside meshes & trajectories |
| **@playcanvas/splat-transform 3.13.1** | Asset conversion & compression CLI (`.ply` → `.spz` / `.sog` / `.glb`) | **MIT** | **Selected** — Lightweight Node CLI |
| **SPZ / SOG / PLY / GLB** | Asset interchange formats | Open specs | **Selected**: `.ply` (canonical archive), `.spz` & `.sog` (compact web delivery), `.glb` (meshes) |
