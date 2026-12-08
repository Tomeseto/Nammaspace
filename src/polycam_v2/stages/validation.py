from __future__ import annotations

import json
import time
from pathlib import Path

from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import EvaluationReport, PoseValidationReport, ReconstructionDataset, StageName, StageResult
from ..core.interfaces import ReconstructionEvaluator
from ..core.logging_utils import RunLogger


class RenderEvaluationSuite(ReconstructionEvaluator):
    """Evaluates visual fidelity (PSNR/SSIM/LPIPS), floaters, and SfM geometry quality."""

    name = "render_eval_suite"

    def evaluate(
        self,
        dataset: ReconstructionDataset,
        raw_ply: Path,
        eval_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        pose_report: PoseValidationReport | None = None,
    ) -> EvaluationReport:
        eval_dir.mkdir(parents=True, exist_ok=True)
        train_summary_path = raw_ply.parent / "training_summary.json"
        if not train_summary_path.is_file():
            raise FileNotFoundError(f"Training summary missing at {train_summary_path}")

        summary = json.loads(train_summary_path.read_text(encoding="utf-8"))
        ev = summary.get("evaluation", {})
        warnings: list[str] = []
        if ev.get("eval_split") == "train_fallback":
            warnings.append("No held-out validation frames available; metrics computed on training subset (not true novel-view generalization).")
        if not ev.get("lpips_available"):
            warnings.append("lpips package not installed in splat-env; LPIPS perceptual metric omitted.")

        report = EvaluationReport(
            eval_split=ev.get("eval_split", "train_fallback"),
            num_eval_views=int(ev.get("num_eval_views", 0)),
            psnr_mean=ev.get("psnr_mean"),
            ssim_mean=ev.get("ssim_mean"),
            lpips_mean=ev.get("lpips_mean"),
            registration_ratio=pose_report.registration_ratio if pose_report else dataset.sparse_points.registration_ratio,
            mean_reprojection_error_px=pose_report.mean_reprojection_error_px if pose_report else dataset.sparse_points.mean_reprojection_error_px,
            num_gaussians=int(summary.get("num_gaussians", 0)),
            low_opacity_floater_pct=ev.get("low_opacity_floater_pct"),
            high_opacity_pct=ev.get("high_opacity_pct"),
            scale_outlier_pct=ev.get("scale_outlier_pct"),
            rendered_views=ev.get("rendered_views", []),
            warnings=warnings,
        )
        (eval_dir / "evaluation_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report


def run_validation_stage(
    dataset: ReconstructionDataset,
    raw_ply: Path,
    eval_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    pose_report: PoseValidationReport | None = None,
    logger: RunLogger | None = None,
) -> tuple[EvaluationReport, StageResult]:
    t0 = time.perf_counter()
    evaluator = RenderEvaluationSuite()
    report = evaluator.evaluate(dataset, raw_ply, eval_dir, config, settings, pose_report=pose_report)
    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Validation ({report.eval_split}, {report.num_eval_views} views): "
            f"PSNR={report.psnr_mean} dB, SSIM={report.ssim_mean}, LPIPS={report.lpips_mean}, "
            f"floaters(<0.02 opa)={report.low_opacity_floater_pct}%",
            stage=StageName.VALIDATION.value,
            data=report.model_dump(exclude={"rendered_views"}),
        )
    return report, StageResult(
        stage=StageName.VALIDATION,
        status="completed",
        duration_sec=dur,
        outputs=report.model_dump(exclude={"rendered_views"}),
        warnings=report.warnings,
    )
