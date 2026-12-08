# NammaSpace · Polycam V2

Local Windows video-to-Gaussian reconstruction studio. A real experiment from F305.mov is already available. Open http://127.0.0.1:8765/viewer?id=c1ebce8c357f4c459dc9508e0e81ace8 while the server is running.

## Start

Open PowerShell in this directory. The installed environment and renderer are project-local.

```powershell
.\start.ps1
```

Open http://127.0.0.1:8765. Choose a recording already in the project root, or upload an MP4 or MOV. Uploaded videos are copied into the local data/uploads folder. Set a segment start and duration in seconds. Duration zero processes the entire video. For the supplied 23-minute capture, start with 30 seconds and a duration of 20 seconds. A full run can consume thousands of frames and substantial disk space.

Choose Preview, Balanced or Detail, or specify individual settings. Quality selection filters near-identical and low-detail frames. Sequential matching is appropriate for video. Exhaustive matching evaluates many more pairs. Each start creates a separate experiment. The dashboard shows native logs and the latest published stage. Resume reuses completed stages and preserves previous partial outputs inside attempts/.

The viewer opens on the first recovered camera. Drag to orbit, scroll to zoom, or select Walk and use WASD with drag-to-look. Reset returns to the first camera. Replay follows the registered sequence. Trajectory and Sparse points toggle diagnostic overlays. Export PLY downloads the trained Gaussian asset. New runs also produce a gzip copy.

## Reinstall

Use Python 3.14 x64, Node with npm, a WebGL2-capable browser and a Windows GPU compatible with Brush. From the project directory run `.\setup.ps1`. This downloads pinned wheels, Brush 0.3.0 and web assets. The script checks the Brush release checksum and keeps its virtual environment and download caches in tools/. WSL and a local CUDA compiler are unnecessary for the tested stack. The optional mesh adapter requires a separate CUDA-enabled pycolmap build.

## Command line

```powershell
& tools/env/Scripts/python -B src/pipeline.py F305.mov --config preview.json
& tools/env/Scripts/python -B src/pipeline.py F305.mov --until poses --start 30 --seconds 20
& tools/env/Scripts/python -B src/pipeline.py --run data/<ready-run-id>
& tools/env/Scripts/python -B src/report.py data/82ef26e533f34d5fa43187ecd146603d data/c1ebce8c357f4c459dc9508e0e81ace8
& tools/env/Scripts/python -B -m unittest discover -s tests -v
node tests/viewer.cjs c1ebce8c357f4c459dc9508e0e81ace8
```

For a different dashboard storage directory, set `$env:POLYCAM_STORAGE='datasets'` before launching. The resolved directory must be inside this project. Runs group frames, camera data, logs, snapshots and models by experiment ID. The original recording stays at its ingestion path. Moving the original breaks future extraction for runs referencing it. Set POLYCAM_PORT to change the loopback port.

## Capture guide

Walk sideways or around objects so the camera sees them from different positions. Keep wall corners, furniture and floor features visible between adjacent viewpoints. Walk slowly through doorways while maintaining overlap on both sides. Revisit distinctive areas from nearby viewpoints. Keep the same lens, focal length and exposure when possible. Fast turns, blank walls, mirrors, moving people and strong rolling shutter make poses and surface appearance harder to recover. A stationary pan offers little triangulation baseline. Record an independent repeat pass for stronger evaluation.
