from __future__ import annotations

from pathlib import Path
from typing import Any

from .registry import load_experiment_manifest


def compare_experiments(experiment_ids_or_paths: list[str | Path], experiments_dir: Path) -> dict[str, Any]:
    """Compare two or more reconstruction runs across configuration, poses, fidelity, and performance."""
    manifests = [load_experiment_manifest(item, experiments_dir) for item in experiment_ids_or_paths]
    if len(manifests) < 2:
        raise ValueError("Need at least two experiments to compare.")

    video_hashes = {m.video_sha256 for m in manifests}
    rows: list[dict[str, Any]] = []
    for m in manifests:
        rows.append(
            {
                "experiment_id": m.experiment_id,
                "project_id": m.project_id,
                "run_id": m.run_id,
                "video_filename": m.video_filename,
                "video_sha256": m.video_sha256[:12],
                "preset": m.config.get("preset"),
                "algorithms": m.algorithms,
                "selected_frames": len(m.selected_frame_ids),
                "registered_frames": m.pose_validation.registered_frames if m.pose_validation else None,
                "registration_ratio": m.pose_validation.registration_ratio if m.pose_validation else None,
                "median_reproj_px": m.pose_validation.median_reprojection_error_px if m.pose_validation else None,
                "eval_split": m.evaluation.eval_split if m.evaluation else None,
                "val_psnr": m.evaluation.psnr_mean if m.evaluation else None,
                "val_ssim": m.evaluation.ssim_mean if m.evaluation else None,
                "val_lpips": m.evaluation.lpips_mean if m.evaluation else None,
                "low_opacity_floater_pct": m.evaluation.low_opacity_floater_pct if m.evaluation else None,
                "num_gaussians": m.training_metrics.num_gaussians if m.training_metrics else None,
                "peak_vram_mb": m.training_metrics.peak_vram_mb if m.training_metrics else None,
                "total_duration_sec": m.total_duration_sec,
                "artifact_sizes_bytes": m.artifact_sizes_bytes,
            }
        )

    baseline = rows[0]
    deltas: list[dict[str, Any]] = []
    for row in rows[1:]:
        delta: dict[str, Any] = {"experiment_id": row["experiment_id"], "vs_baseline": baseline["experiment_id"]}
        for key in ("val_psnr", "val_ssim", "val_lpips", "num_gaussians", "peak_vram_mb", "total_duration_sec"):
            b_val = baseline.get(key)
            c_val = row.get(key)
            if isinstance(b_val, (int, float)) and isinstance(c_val, (int, float)):
                delta[f"delta_{key}"] = round(c_val - b_val, 4)
        deltas.append(delta)

    return {
        "same_source_video": len(video_hashes) == 1,
        "experiments": rows,
        "deltas_vs_first": deltas,
    }
