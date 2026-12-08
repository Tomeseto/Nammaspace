from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import ExperimentManifest, ReconstructionDataset, utc_now_iso
from ..core.logging_utils import RunLogger


def collect_dependency_versions(settings: AppSettings) -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "scipy", "cv2", "open3d", "fastapi", "pydantic"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            pass
    if settings.tools.colmap_bin:
        versions["colmap_bin"] = settings.tools.colmap_bin
    if settings.tools.ffmpeg_bin:
        versions["ffmpeg_bin"] = settings.tools.ffmpeg_bin
    if settings.tools.splat_python:
        versions["splat_python"] = settings.tools.splat_python
    return versions


def save_experiment_manifest(
    manifest: ExperimentManifest,
    run_dir: Path,
    experiments_dir: Path,
) -> Path:
    run_manifest = run_dir / "experiment.json"
    run_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    experiments_dir.mkdir(parents=True, exist_ok=True)
    global_manifest = experiments_dir / f"{manifest.experiment_id}.json"
    global_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    index_file = experiments_dir / "index.jsonl"
    summary_row = {
        "experiment_id": manifest.experiment_id,
        "project_id": manifest.project_id,
        "run_id": manifest.run_id,
        "created_at": manifest.created_at,
        "video_sha256": manifest.video_sha256,
        "video_filename": manifest.video_filename,
        "preset": manifest.config.get("preset"),
        "algorithms": manifest.algorithms,
        "val_psnr": manifest.evaluation.psnr_mean if manifest.evaluation else None,
        "val_ssim": manifest.evaluation.ssim_mean if manifest.evaluation else None,
        "val_lpips": manifest.evaluation.lpips_mean if manifest.evaluation else None,
        "num_gaussians": manifest.training_metrics.num_gaussians if manifest.training_metrics else None,
        "peak_vram_mb": manifest.training_metrics.peak_vram_mb if manifest.training_metrics else None,
        "total_duration_sec": manifest.total_duration_sec,
        "manifest_path": str(global_manifest.resolve()),
    }
    with open(index_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(summary_row) + "\n")
    return global_manifest


def load_experiment_manifest(path_or_id: str | Path, experiments_dir: Path) -> ExperimentManifest:
    p = Path(path_or_id)
    if p.is_file():
        return ExperimentManifest.model_validate_json(p.read_text(encoding="utf-8"))
    candidate = experiments_dir / f"{path_or_id}.json"
    if candidate.is_file():
        return ExperimentManifest.model_validate_json(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Experiment manifest not found: {path_or_id}")


def list_experiments(experiments_dir: Path) -> list[dict[str, Any]]:
    if not experiments_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for p in sorted(experiments_dir.glob("exp_*.json"), reverse=True):
        try:
            m = ExperimentManifest.model_validate_json(p.read_text(encoding="utf-8"))
            items.append(
                {
                    "experiment_id": m.experiment_id,
                    "project_id": m.project_id,
                    "run_id": m.run_id,
                    "created_at": m.created_at,
                    "video_sha256": m.video_sha256,
                    "video_filename": m.video_filename,
                    "preset": m.config.get("preset"),
                    "algorithms": m.algorithms,
                    "registration_ratio": m.pose_validation.registration_ratio if m.pose_validation else None,
                    "val_psnr": m.evaluation.psnr_mean if m.evaluation else None,
                    "val_ssim": m.evaluation.ssim_mean if m.evaluation else None,
                    "val_lpips": m.evaluation.lpips_mean if m.evaluation else None,
                    "num_gaussians": m.training_metrics.num_gaussians if m.training_metrics else None,
                    "peak_vram_mb": m.training_metrics.peak_vram_mb if m.training_metrics else None,
                    "total_duration_sec": m.total_duration_sec,
                    "manifest_path": str(p.resolve()),
                }
            )
        except Exception:
            continue
    return items


def new_experiment_id() -> str:
    return f"exp_{utc_now_iso()[:10].replace('-', '')}_{uuid.uuid4().hex[:8]}"
