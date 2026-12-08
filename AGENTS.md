# AGENTS.md — Polycam V2 Engineering Rules

Rules for all AI coding agents and engineers working in `NammaspaceV2`:

1. **Workspace Isolation**: Never modify, overwrite, or delete files inside the sibling `NammaSpace` repository. Keep all source code, tests, and documentation inside `NammaspaceV2`, and store large videos, datasets, checkpoints, and outputs in the configured storage directory (`POLYCAM_STORAGE_DIR`), outside version control.
2. **Modularity Is Mandatory**: Every pipeline capability (frame selection, feature matching, pose estimation, depth estimation, geometry initialization, Gaussian training, spatial partitioning, mesh generation, asset export, evaluation) must adhere to the standardized interfaces in `src/polycam_v2/core/interfaces.py`. Do not hardcode backend-specific assumptions across stage boundaries.
3. **Strict Coordinate Contracts**: Explicitly store and validate camera conventions (`OPENCV_COLMAP_Y_DOWN` vs `THREEJS_Y_UP`), `world_to_cam` / `cam_to_world` semantics, intrinsics scaling on image resize, and shared `scene_to_viewer` transforms. Never silently ignore convention mismatches.
4. **Honesty & Grounded Reporting**:
   - Never fabricate progress percentages, ETAs, PSNR/SSIM/LPIPS metrics, or test results.
   - Never fake or stub reconstruction outputs inside the real execution path.
   - Never claim an end-to-end pass without running a real video through the pipeline after your final edits.
5. **Hardware & Memory Discipline (6 GB VRAM / 16 GB RAM)**:
   - Run at most one GPU-heavy task at a time via the job worker GPU lock.
   - Preserve high-resolution source frames while training at configurable capped resolutions (`768`–`1280` px) and bounded Gaussian budgets.
   - Handle `torch.cuda.OutOfMemoryError` gracefully and checkpoint before/during long runs.
6. **Licensing & Safety**:
   - Keep research-only / non-commercial weights strictly opt-in and clearly separated from Apache-2.0 / MIT / BSD baseline modules.
   - Never commit videos, `.ply`, `.spz`, `.sog`, checkpoints, databases, or `.env` secrets to Git.
   - Do not commit or push without explicit user authorization.
7. **Documentation Hygiene**: Update `PLANS.md`, `DECISIONS.md`, `EXPERIMENTS.md`, `KNOWN_ISSUES.md`, and `HANDOFF.md` at each meaningful milestone.
