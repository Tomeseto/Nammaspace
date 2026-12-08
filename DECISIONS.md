# Decisions

- Use native Windows wheels and the checksum-verified Brush binary for the first release. The tested machine already supports the required graphics backend. This keeps the setup small enough for the 6 GB GPU and avoids a second operating system.
- PyAV exposes FFmpeg presentation timestamps and frame rotation with one pinned wheel. Pillow and NumPy implement the current quality filter. COLMAP owns undistortion and intrinsics scaling.
- Fit one camera with radial distortion for a clip from a single lens. Keep all mapper components. Use the largest component and reject low registration, sparse support or excessive reprojection error.
- Use Brush's native Gaussian refinement and PLY snapshots. Record it as a distinct baseline. The original graphdeco splitting schedule and gsplat AbsGS require a separate trainer experiment.
- Serve standard HTML and ES modules with a small Python loopback server. This removes a build step and lets the CLI, API and viewer share the same disk artifacts. The frontend has no remote script or font dependencies.
- The user restricted storage to this project. Input and output paths resolve under its root. Capture uploads use opaque IDs and streamed writes. Keep every experiment independently reproducible from its input reference and settings.
- Source video is monocular. All reconstructed dimensions use arbitrary units. A future scale annotation can store two validated world points and a measured distance, with scale equal to distance divided by the Euclidean distance between the points. Keep metric calibration separate from engine coordinates.
