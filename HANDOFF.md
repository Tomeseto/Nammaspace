# Continuation notes

The project lives entirely in the named Desktop directory. The local dashboard is http://127.0.0.1:8765. The best tested original-video run is c1ebce8c357f4c459dc9508e0e81ace8. Navigate directly to http://127.0.0.1:8765/viewer?id=c1ebce8c357f4c459dc9508e0e81ace8. Use .\start.ps1 after stopping or rebooting the server.

## Host and dependencies

Windows native execution, RTX 4050 Laptop GPU, 6,141 MiB device memory, NVIDIA driver 621.47, driver-reported CUDA 13.5. Available disk at initial inspection was 83.1 GB. Python 3.14.6, Node 26.2.0. pycolmap 4.2.1 CPU build, PyAV 19.0.2, Pillow 13.0.0, NumPy 2.5.5, Brush 0.3.0, Three.js 0.170.0, GaussianSplats3D 0.4.7, Playwright Core 1.55.0. npm lockfile and requirements.txt record versions. Brush provenance and checksum verification are in setup.ps1.

## Working commands

Run from this folder in PowerShell.

```powershell
.\start.ps1
& tools/env/Scripts/python -B src/pipeline.py F305.mov --config preview.json
& tools/env/Scripts/python -B src/report.py data/82ef26e533f34d5fa43187ecd146603d data/c1ebce8c357f4c459dc9508e0e81ace8
& tools/env/Scripts/python -B -m unittest discover -s tests -v
$env:TEMP=$env:TMP=(Resolve-Path tools/tmp).Path
node tests/viewer.cjs c1ebce8c357f4c459dc9508e0e81ace8
& tools/env/Scripts/python -B tests/upload_recovery.py data/82ef26e533f34d5fa43187ecd146603d
```

The browser and upload tests need the server running. The upload test creates a new local MP4 and experiment and exercises cancellation on that test job. In a fresh install run .\setup.ps1 first. CHROME_PATH overrides the browser executable for the browser test.

## Evidence and continuation

- Two real reconstruction passes on F305.mov completed. The best run registered 40/40, exported 31,435 Gaussians and scored 26.294 dB PSNR and 0.8526 SSIM on five appearance holdouts. The trained model is data/c1ebce8c357f4c459dc9508e0e81ace8/exports/export_5000.ply. The same folder contains a live-viewer screenshot and eval renders.
- Four contract tests passed. Chrome loaded the actual Gaussian scene and exercised navigation, diagnostic overlays and path replay. Upload/recovery regression 8161a757110c4c95b86d6b49bf3852b0 completed after taking a 1,000-step checkpoint, cancelling and continuing to step 2,400. Its model.json lists both raw and compressed exports.
- Pipeline and adapter dispatch are in src/pipeline.py and src/registry.py. HTTP/worker lifecycle is in src/server.py. Evaluation and optional dense reconstruction are in src/report.py and src/geometry.py. The UI is served directly from src/.
- See EXPERIMENTS.md for the comparison, EVALUATION.md for split limitations, KNOWN_ISSUES.md for observed failures and ARCHITECTURE.md for artifact contracts. The first original-video runs predate blocks.json, gzip export and trajectory warnings. Their original artifacts were preserved.
- For continued quality work, reuse the exact calibrated dataset, obtain an independent pass, and compare a higher-resolution run at fixed poses. Measure image-boundary streaks and missing surfaces. Validate a larger segment before investing in whole-building partitioning.
