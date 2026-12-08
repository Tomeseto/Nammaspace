# Limitations and observed failures

- Original MOV validation covers seconds 30–50. The whole 23-minute capture has not been reconstructed. The observed desks are recognizable near captured positions. Unseen surfaces exhibit floating streaks, missing coverage and blur.
- The five appearance holdouts come from one trajectory. An independent capture pass, human visual approval, metric scale and drift ground truth are outstanding. Input cameras share a single focal model. Lens switching, stabilization changes and variable focal length may degrade results.
- The native pycolmap wheel reports has_cuda=False. The optional geometry commands require a CUDA-enabled COLMAP build. A dense cloud, aligned mesh and collision surface have not been validated. Building-scale partition training, streaming, depth supervision, learned matching, LPIPS and AbsGS are outside the implemented baseline.
- Resume restores Gaussian parameters and the iteration schedule from a complete PLY. Brush initializes fresh optimizer state. This is a warm continuation and may yield different final weights from uninterrupted training.
- An initial replay test exposed a negative index when a requestAnimationFrame timestamp preceded the click timestamp. The index is clamped. Headless Chrome rejected pointer lock, so walk mode now uses drag-to-look. Both regression paths passed browser verification.
- An immediate Windows retry initially encountered a sharing delay while archiving the cancelled engine log. A bounded retry and subsequent full upload/cancel/resume test passed.
- Device-wide VRAM samples can miss transient peaks. Browser frame timings use animation-frame intervals. These values depend on the machine and display state.
- Brush and SfM can vary between runs despite saved seeds. Run-to-run initialization differences were observed. Preserve the exact sparse dataset for controlled trainer comparisons.
- Desktop process ownership affects cancellation after a server restart. The current server can cancel workers it spawned. A live previous worker retains a file lock until it exits.
- The candidate catalog establishes sources and repository-level licensing metadata. Model-specific terms and Windows resource benchmarks for uninstalled research alternatives still need independent verification.
