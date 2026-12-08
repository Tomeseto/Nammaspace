# System design

The loopback HTTP server streams uploads directly to local disk. A UUID identifies an immutable experiment configuration. The web worker and CLI call the same Python pipeline. The server owns a child process per active job. Windows file locks protect a storage root and an individual experiment from overlapping reconstruction workers. JSON metadata writes use same-directory atomic replacement. The dashboard polls manifests and limited log tails. A backend choice comes from installed adapters in src/registry.py.

| Stage | Input | Persistent output and implementation |
|---|---|---|
| Ingestion and inspection | Local MP4/MOV | Source reference, SHA-256, stream metadata, rotation and time base through PyAV |
| Sampling and selection | Timestamped decoded frames | Original-resolution, display-oriented JPEGs, frame timestamps, blur score and duplicate decisions. Uniform and quality-based adapters |
| Feature matching | Selected images | pycolmap SIFT features and verified sequential or exhaustive pairs in features.db |
| Pose and geometry | Verified pairs | All sparse components, selected reconstruction with SIMPLE_RADIAL intrinsics, registered-image diagnostics |
| Dataset conversion | Selected reconstruction | Undistorted images, PINHOLE calibrations, proper world-to-camera rotations, centers and sparse points in shared world coordinates |
| Block assignment | Registered cameras | One scene with camera names and camera-center bounds in blocks.json for new runs |
| Training | Standard COLMAP sparse dataset and training split | Brush with refinement, intermediate parameter snapshots, held-out renders, logs and device memory samples |
| Export and evaluation | Final trained Gaussians | Binary PLY, gzip on new runs, report.json, point overlays, evaluation images |
| Optional geometry | Undistorted workspace | src/geometry.py runs CUDA PatchMatch, stereo fusion and Poisson meshing under a compatible build |
| Viewer | Exported PLY plus dataset manifest | Local Three.js Gaussian renderer, orbit/walk, path playback, optional PLY mesh and measured browser frame cadence |

Camera matrices in dataset.json transform world coordinates into OpenCV camera coordinates. Center is minus transposed rotation times translation. Undistortion performs resizing and camera recalibration together. Image dimensions and rotation matrices are checked before training. In the viewer, forward is row 3 of the recovered rotation and camera up is minus row 2. Geometry retains the COLMAP world frame and arbitrary scale.

Replace a pose backend by registering a function accepting the experiment path and manifest. It must produce dataset/images, dataset/sparse, dataset.json, poses.json and sparse.ply in these conventions. The trainer consumes those outputs. A trainer adapter writes exports, model.json and its evaluation evidence. Brush log parsing lives in report.py and needs a corresponding evaluator for another engine. Selectors and matchers have narrower callable contracts in pipeline.py. Geometry functions can also be called directly. A folder represents a run, and runs sharing a source hash form a comparison group.

A cancelled stage is archived before retry. The trainer accepts a complete parameter snapshot, verifies binary payload length and starts Brush at its saved iteration with dataset/init.ply. Optimizer statistics restart. Device memory measurements are periodic, device-wide samples. Wall durations include process startup and artifact I/O.
