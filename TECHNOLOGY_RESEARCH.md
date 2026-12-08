# Technology selection

## Installed baseline

| Layer | Choice and evidence | Trade-off |
|---|---|---|
| Decode | PyAV 19.0.2 with FFmpeg libraries. Presentation timestamps, metadata and portrait rotation worked on the supplied MOV. | FFmpeg CLI would need separate deployment. OpenCV is useful for flow and learned selection later. |
| Image processing | NumPy 2.5.5 and Pillow 13.0.0. Selected full-resolution frames survive later downsampling. | Thumbnail sharpness and duplicate scores have limited scene understanding. |
| Poses | pycolmap 4.2.1, SIFT, sequential matching and incremental mapping. CPU wheel runs on Python 3.14 Windows. | CPU matching is a time cost on long sequences. GLOMAP/global mapping is a candidate once large capture graphs exist. |
| Gaussian training | Brush 0.3.0 Windows release. The verified native executable accepts the calibrated dataset, splits appearance-training views, refines, evaluates and exports. | Its refinement and optimizer are engine-specific. gsplat/Splatfacto offer more direct research controls but add a compatible Torch/CUDA environment. LichtFeld is a larger native studio. OpenSplat is another native trainer with different licensing. |
| Viewer | Three.js 0.170.0 and GaussianSplats3D 0.4.7. Local WebGL renderer consumes the actual binary PLY and uses recovered camera poses. | Spark and PlayCanvas are alternatives for larger scenes and compact formats. SuperSplat is an editor. |
| Storage | Structured JSON, image directories, COLMAP binaries, PLY and gzip. | PLY preserves conventional covariance, opacity and colour parameters. SPZ and SOG need conversion and viewer-compatibility validation. glTF/GLB can carry conventional surfaces. |

The installed Brush LICENSE contains Apache 2.0. pycolmap and PyAV package metadata declare BSD-3-Clause. Pillow declares MIT-CMU. NumPy declares BSD-3-Clause, 0BSD, MIT, Zlib and CC0-1.0. The Three.js and GaussianSplats3D packages use MIT. The installed avcodec DLL reports **LGPL version 3 or later** through avcodec_license(). Preserve notices and examine binary redistribution obligations before packaging. Source-code licenses and model-weight permissions are distinct. This baseline downloads no learned vision weights. See [FFmpeg licensing](https://ffmpeg.org/legal.html), [COLMAP](https://github.com/colmap/colmap), [PyAV](https://github.com/PyAV-Org/PyAV), [Brush v0.3.0](https://github.com/ArthurBrussee/brush/tree/v0.3.0) and [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D).

## Candidates

research-sources.json records the upstream source URL, description and available SPDX classification. Its metadata describes the repository default branch. A NOASSERTION entry requires reading the corresponding license files. The source register and this comparison do not constitute a redistribution audit of uninstalled binary variants or model weights.

| Family | Technologies investigated | Reason to revisit |
|---|---|---|
| Temporal selection | CoTracker, SAM 2, OpenCV optical flow | Track overlap or mask moving objects if actual SfM failures implicate motion. Learned models introduce weight terms and GPU usage. |
| Correspondence | SIFT, ALIKED, LightGlue, HLoc, RoMa | Sparse learned matches may recover difficult frames. RoMa supplies dense correspondences and requires a sampling policy. HLoc orchestrates detectors and matchers. Test against the sequential SIFT baseline with fixed inputs. |
| Pose and depth priors | VGGT, MASt3R, MASt3R-SLAM, Depth Anything 3, Video Depth Anything, MoGe-2, MapAnything | Evaluate relative depth, consistency and VRAM on the same held-out pass. MASt3R's repository specifies noncommercial terms. For Video Depth Anything and DA3, check the exact checkpoint model card, since different variants have different terms. No candidate weight is approved for commercial bundling by this review. |
| Long videos | LongSplat, global COLMAP mapping | Joint pose and appearance refinement is relevant for drift. LongSplat introduces learned priors and additional licensing and memory dependencies. [Official LongSplat repository](https://github.com/NVlabs/LongSplat) |
| Fidelity | AbsGS, Mip-Splatting, 3DGUT, DN-Splatter, 2D Gaussian Splatting, SuGaR, Scaffold-GS | Compare densification, anti-aliasing, camera projection, normal/depth supervision, surface representations and anchors separately. AbsGS is a future gsplat strategy and does not map directly onto Brush's optimizer. |
| Large scenes | VastGaussian, Hierarchical 3DGS, Octree-GS, overlapping spatial blocks | Build global pose consistency before spatial division. Add visibility-aware overlap, boundary checks, shared world transforms and LOD only with multi-block data. [VastGaussian](https://vastgaussian.github.io/) |
| Surface reconstruction | Open3D, OpenMVS, COLMAP MVS, TSDF fusion, Poisson reconstruction, MILo | COLMAP MVS reuses the calibrated dataset. TSDF needs aligned confident depth, Poisson needs oriented samples, and MILo adds a separate optimization method. Use calibration targets for metric claims. |

Research implementations derived from the original graphdeco stack can carry research-specific terms. Record the exact commit, submodule licenses and weight license before adopting any one of these. Hardware feasibility of the uninstalled methods on 6 GB remains unbenchmarked.
