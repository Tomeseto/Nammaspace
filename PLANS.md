# PLANS.md — Polycam V2 Development Roadmap & Status

## Phase Checklist
- [x] **Phase 0 — Environment & Architecture** (RTX 4050 6 GB / Windows 11 inspected, stack researched, licenses audited, architecture & dataset contracts defined)
- [x] **Phase 1 — Working Command-Line Reconstruction** (14-stage modular CLI pipeline verified end-to-end: FFmpeg → OpenCV quality/keyframes → COLMAP → gsplat CUDA → validation → Open3D mesh → PLY/SPZ export)
- [x] **Phase 2 — Application Integration** (FastAPI REST + SSE backend, SQLite + JSON manifests, GPU-locked local worker queue, multipart MP4/MOV upload + ffprobe metadata)
- [x] **Phase 3 — Interactive Viewer** (React + TypeScript + Vite UI, Three.js + Spark `SplatMesh` 3D viewer with Orbit & WASD First-Person controls, trajectory/sparse/mesh overlays, telemetry HUD, asset export)
- [x] **Phase 4 — Reliability & Optional Geometry** (Atomic checkpoints, GPU resume tested, OOM auto-retry guard, pose validation rejection tests, Open3D Poisson GLB mesh + floor RANSAC, metric scale calibration API, spatial grid partitioner)
- [x] **Phase 5 — Experimental Infrastructure** (Self-contained `experiment.json` manifests, deterministic held-out evaluation splits, PSNR/SSIM evaluation, `compare_runs` CLI & UI)
- [x] **Phase 6 — Initial Optimization** (Controlled ablations run on `tum_fr3_office.mp4`: `vocab_tree` improved registration 67.2% → 96.7%; `DefaultStrategy` retained as fast/balanced baseline over short-run `AbsGS` and `MCMC`; denser `sequential` loop detection period `3` integrated)
- [x] **Phase 7 — Final Validation & Handoff** (Unmodified 280.7 MB HEVC `.mov` video `arkit_41069048.mov` completed full API upload → reconstruction → mesh → export; `pytest` 13/13 passed; frontend build passed; interactive Chrome DevTools check blocked by missing host `DevToolsActivePort` and documented in `KNOWN_ISSUES.md`)
