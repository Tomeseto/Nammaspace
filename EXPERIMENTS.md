# EXPERIMENTS.md — Experiment Registry

Every reconstruction run saves `experiment.json` inside its run directory and indexes it in `%LOCALAPPDATA%\PolycamV2\storage\experiments\index.jsonl`.

## Recorded Experiments

| Experiment ID | Video / Sequence | Major Variable | Registered Frames | Val Views | Val PSNR (dB) | Val SSIM | Floaters (<0.02 opa) | Gaussians | Peak VRAM | Total Time | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `exp_20261208_4524e7bb` | `tum_fr3_office.mp4` (61f) | Phase 1 smoke (`SIFT` + `seq`, 1000 iters) | 35/61 (57.4%) | 3 | 19.53 | 0.7856 | 8.13% | 22,773 | 105.3 MB | 30.7 s | Passed |
| `exp_20261208_74dff216` | `tum_fr3_office.mp4` (61f) | `SIFT` + `sequential` + `Default` (2500 iters) | 41/61 (67.2%, 3 comps) | 4 | 19.25 | 0.7761 | 13.69% | 78,292 | 136.4 MB | 79.7 s | Passed |
| `exp_20261208_7ff121e5` | `tum_fr3_office.mp4` (61f) | `SIFT` + `vocab_tree` + `Default` (2500 iters) | **59/61 (96.7%, unified)** | 6 | 18.48 | 0.7482 | 12.26% | 83,454 | 141.0 MB | 101.3 s | Passed |
| `exp_20261208_377e80b3` | `tum_fr3_office.mp4` (61f) | `vocab_tree` + `AbsGS` + `Mip` (2500 iters) | 59/61 (96.7%) | 6 | 17.76 | 0.7472 | 11.54% | 70,953 | 131.3 MB | 46.5 s | Passed |
| `exp_20261208_4309fd9b` | `tum_fr3_office.mp4` (61f) | `vocab_tree` + `MCMC` (cap 100k, 2500 iters) | 59/61 (96.7%) | 6 | 17.45 | 0.7085 | **6.81%** | 7,053 | 98.6 MB | 44.1 s | Passed |
| `exp_20261208_9dd6467a` | `arkit_41069048.mov` (1920x1440 HEVC, 280.7 MB) | `balanced` (`vocab_tree`, 1024px, 5000 iters, Mip + Open3D mesh) | 49/90 (54.4%, 2 comps) | 6 | **19.69** | **0.8532** | 10.78% | 601,292 | 465.3 MB | 289.0 s | Passed |

## Key Experimental Findings
1. **`vocab_tree` Loop Closure**: On the `tum_fr3_office` loop, `vocab_tree` raised COLMAP frame registration from `67.2%` (3 disconnected models) to `96.7%` (single connected room).
2. **Short-Run `DefaultStrategy` vs `AbsGS`/`MCMC`**: At 2,500 iterations on low-res footage, standard `DefaultStrategy` reached higher held-out PSNR/SSIM (`18.48 dB`) than `AbsGS` (`17.76 dB`, higher elongation `18.2%`) and `MCMC` (`17.45 dB`, grew slowly at 1.05x/100 steps). `DefaultStrategy` remains the fast/balanced default while `AbsGS` and `MCMC` stay available for longer runs.
3. **Real `.mov` Validation (`arkit_41069048.mov`)**: Completed end-to-end via live FastAPI upload + worker queue (`19.69 dB` PSNR, `0.8532` SSIM on 6 held-out views; 173,725-vertex Poisson GLB mesh; 11.1 MB `.spz`). Visual inspection of held-out PNGs confirms clean towel/tile reconstruction alongside expected translucent streak/haze artifacts on glossy tiles and the glass shower partition.
