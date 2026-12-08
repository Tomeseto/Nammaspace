from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from ..config.settings import AppSettings, PipelineConfig, resolve_settings
from ..core.contracts import (
    EvaluationReport,
    ExperimentManifest,
    PoseValidationReport,
    ReconstructionDataset,
    StageName,
    StageResult,
    TrainingMetrics,
)
from ..core.logging_utils import RunLogger
from ..experiments.registry import collect_dependency_versions, new_experiment_id, save_experiment_manifest
from .dense_geometry import run_dense_geometry_stage
from .export import run_export_stage
from .frame_extract import extract_frames
from .frame_quality import analyze_frame_quality
from .gaussian_init import run_gaussian_init_stage
from .gaussian_train import run_gaussian_training_stage
from .keyframe_select import select_keyframes
from .mesh_gen import run_mesh_generation_stage
from .pose_estimate import run_pose_and_sparse_stages
from .spatial import get_scene_partitioner
from .validation import run_validation_stage
from .video_ingest import ingest_video
from .video_metadata import inspect_video_metadata

STAGE_ORDER: list[StageName] = [
    StageName.VIDEO_INGEST,
    StageName.VIDEO_METADATA,
    StageName.FRAME_EXTRACT,
    StageName.FRAME_QUALITY,
    StageName.KEYFRAME_SELECT,
    StageName.POSE_ESTIMATE,
    StageName.SPARSE_GEOMETRY,
    StageName.DENSE_GEOMETRY,
    StageName.GAUSSIAN_INIT,
    StageName.GAUSSIAN_TRAIN,
    StageName.VALIDATION,
    StageName.MESH_GENERATION,
    StageName.ASSET_EXPORT,
    StageName.VISUALIZATION_PREP,
]


def _stage_index(stage: StageName | str) -> int:
    s = StageName(stage) if isinstance(stage, str) else stage
    return STAGE_ORDER.index(s)


def _save_dataset(dataset: ReconstructionDataset, run_dir: Path) -> Path:
    path = run_dir / "dataset.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def _load_dataset(run_dir: Path) -> ReconstructionDataset:
    path = run_dir / "dataset.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found in {run_dir}")
    return ReconstructionDataset.model_validate_json(path.read_text(encoding="utf-8"))


def run_reconstruction_pipeline(
    video_path: Path | None,
    project_id: str,
    run_id: str | None = None,
    config: PipelineConfig | None = None,
    settings: AppSettings | None = None,
    start_stage: StageName | str = StageName.VIDEO_INGEST,
    source_run_id: str | None = None,
    resume_checkpoint: Path | None = None,
    copy_video: bool = True,
    cancel_flag: Callable[[], bool] | None = None,
    event_listener: Callable[[dict[str, Any]], None] | None = None,
) -> ExperimentManifest:
    """Execute the full modular Polycam V2 reconstruction pipeline or resume from an earlier stage."""
    t_pipeline_start = time.perf_counter()
    cfg = config or PipelineConfig()
    app = settings or resolve_settings()
    rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
    exp_id = new_experiment_id()

    run_dir = app.storage.datasets_dir / project_id / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    if source_run_id and source_run_id != rid:
        src_run_dir = app.storage.datasets_dir / project_id / source_run_id
        if not (src_run_dir / "dataset.json").is_file():
            raise FileNotFoundError(f"Source run dataset.json not found: {src_run_dir}")
        import shutil
        for fname in ("dataset.json", "video_metadata.json", "init_points.ply"):
            src_f = src_run_dir / fname
            if src_f.is_file():
                shutil.copy2(src_f, run_dir / fname)
        if (src_run_dir / "sfm").is_dir() and not (run_dir / "sfm").exists():
            shutil.copytree(src_run_dir / "sfm", run_dir / "sfm")
    videos_dir = app.storage.videos_dir / project_id
    frames_dir = app.storage.frames_dir / project_id / rid
    sfm_dir = run_dir / "sfm"
    dense_dir = run_dir / "dense"
    train_dir = app.storage.checkpoints_dir / project_id / rid
    eval_dir = run_dir / "eval"
    mesh_dir = run_dir / "mesh"
    export_dir = app.storage.models_dir / project_id / rid

    logger = RunLogger(
        log_file=run_dir / "pipeline.log",
        jsonl_file=run_dir / "events.jsonl",
        listener=event_listener,
    )

    start_idx = _stage_index(start_stage)
    stage_timings: dict[str, float] = {}
    warnings: list[str] = []
    errors: list[str] = []

    (run_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    def _check_cancel() -> None:
        if cancel_flag and cancel_flag():
            raise InterruptedError("Pipeline cancelled by user request.")

    def _emit_stage(stage: StageName, status: str, payload: dict[str, Any] | None = None) -> None:
        logger.emit(
            f"Stage {stage.value} {status}",
            stage=stage.value,
            data={"stage_status": status, **(payload or {})},
        )

    def _record_result(res: StageResult) -> None:
        stage_timings[res.stage.value] = round(res.duration_sec, 3)
        warnings.extend(res.warnings)
        _emit_stage(res.stage, res.status, {"duration_sec": round(res.duration_sec, 3), **res.outputs})

    try:
        dataset: ReconstructionDataset
        staged_video: Path | None = None
        pose_report: PoseValidationReport | None = None
        init_ply = run_dir / "init_points.ply"
        train_metrics: TrainingMetrics | None = None
        eval_report: EvaluationReport | None = None
        mesh_artifacts: dict[str, Any] | None = None
        exported: dict[str, str] = {}

        if start_idx > 0:
            dataset = _load_dataset(run_dir)
            if (sfm_dir / "pose_validation.json").is_file():
                pose_report = PoseValidationReport.model_validate_json(
                    (sfm_dir / "pose_validation.json").read_text(encoding="utf-8")
                )
        else:
            dataset = ReconstructionDataset(
                dataset_id=f"ds_{project_id}_{rid}",
                project_id=project_id,
                run_id=rid,
            )

        # Stage 1: Video Ingestion
        if start_idx <= _stage_index(StageName.VIDEO_INGEST):
            _check_cancel()
            _emit_stage(StageName.VIDEO_INGEST, "started")
            if video_path is None:
                raise ValueError("video_path is required when starting at video_ingest")
            staged_video, sha256, size_bytes, res = ingest_video(
                video_path, videos_dir, copy_source=(copy_video and cfg.copy_source_video), logger=logger
            )
            _record_result(res)
        else:
            if dataset.video_metadata is None:
                raise ValueError("Cannot skip video_ingest without existing video_metadata in dataset.json")
            staged_video = Path(video_path) if video_path else next(videos_dir.glob("input_*"), None)
            sha256 = dataset.video_metadata.sha256
            size_bytes = dataset.video_metadata.file_size_bytes

        # Stage 2: Video Metadata
        if start_idx <= _stage_index(StageName.VIDEO_METADATA):
            _check_cancel()
            _emit_stage(StageName.VIDEO_METADATA, "started")
            assert staged_video is not None
            meta, res = inspect_video_metadata(
                staged_video,
                sha256=sha256,
                file_size_bytes=size_bytes,
                tools=app.tools,
                output_json=run_dir / "video_metadata.json",
                logger=logger,
            )
            dataset.video_metadata = meta
            _save_dataset(dataset, run_dir)
            _record_result(res)

        # Stage 3: Frame Extraction
        if start_idx <= _stage_index(StageName.FRAME_EXTRACT):
            _check_cancel()
            _emit_stage(StageName.FRAME_EXTRACT, "started")
            assert staged_video is not None and dataset.video_metadata is not None
            frames, res = extract_frames(
                staged_video, dataset.video_metadata, frames_dir, cfg, app.tools, logger=logger
            )
            dataset.frames = frames
            _save_dataset(dataset, run_dir)
            _record_result(res)

        # Stage 4: Frame Quality Analysis
        if start_idx <= _stage_index(StageName.FRAME_QUALITY):
            _check_cancel()
            _emit_stage(StageName.FRAME_QUALITY, "started")
            frames, res = analyze_frame_quality(dataset.frames, cfg, logger=logger)
            dataset.frames = frames
            _save_dataset(dataset, run_dir)
            _record_result(res)

        # Stage 5: Keyframe Selection & Train/Val Split
        if start_idx <= _stage_index(StageName.KEYFRAME_SELECT):
            _check_cancel()
            _emit_stage(StageName.KEYFRAME_SELECT, "started")
            _, res = select_keyframes(dataset.frames, cfg, logger=logger)
            if cfg.cleanup_intermediates:
                removed_unselected = 0
                for f in dataset.frames:
                    if f.split == "unselected":
                        for p_str in (f.source_image_path, f.working_image_path):
                            if p_str:
                                p_obj = Path(p_str)
                                if p_obj.is_file():
                                    p_obj.unlink(missing_ok=True)
                                    removed_unselected += 1
                if removed_unselected and logger:
                    logger.emit(
                        f"Storage-lean cleanup: removed {removed_unselected} unselected frame files",
                        stage=StageName.KEYFRAME_SELECT.value,
                    )
            _save_dataset(dataset, run_dir)
            _record_result(res)

        # Stage 6 & 7: Pose Estimation + Sparse Geometry
        if start_idx <= _stage_index(StageName.SPARSE_GEOMETRY):
            _check_cancel()
            _emit_stage(StageName.POSE_ESTIMATE, "started")
            dataset, pose_report, res_pose, res_sparse = run_pose_and_sparse_stages(
                dataset,
                sfm_dir,
                cfg,
                app,
                logger=logger,
                on_progress=lambda st, data: logger.emit(f"SfM: {data}", stage=st, data=data),
            )
            dataset.spatial_blocks = get_scene_partitioner(cfg).partition(dataset, cfg)
            (sfm_dir / "pose_validation.json").write_text(pose_report.model_dump_json(indent=2), encoding="utf-8")
            _save_dataset(dataset, run_dir)
            _record_result(res_pose)
            _record_result(res_sparse)

        # Stage 8: Optional Dense Geometry
        if start_idx <= _stage_index(StageName.DENSE_GEOMETRY):
            _check_cancel()
            _emit_stage(StageName.DENSE_GEOMETRY, "started")
            dataset, res = run_dense_geometry_stage(
                dataset,
                dense_dir,
                cfg,
                app,
                logger=logger,
                on_progress=lambda st, data: logger.emit(f"Dense: {data}", stage=st, data=data),
            )
            _save_dataset(dataset, run_dir)
            _record_result(res)

        # Stage 9: Gaussian Initialization
        if start_idx <= _stage_index(StageName.GAUSSIAN_INIT):
            _check_cancel()
            _emit_stage(StageName.GAUSSIAN_INIT, "started")
            init_ply, res = run_gaussian_init_stage(dataset, init_ply, cfg, logger=logger)
            _record_result(res)

        # Stage 10: Gaussian Training
        raw_ply = train_dir / "raw_splats.ply"
        if start_idx <= _stage_index(StageName.GAUSSIAN_TRAIN):
            _check_cancel()
            _emit_stage(StageName.GAUSSIAN_TRAIN, "started")
            train_metrics, res = run_gaussian_training_stage(
                dataset,
                init_ply,
                train_dir,
                cfg,
                app,
                resume_checkpoint=resume_checkpoint,
                cancel_flag=cancel_flag,
                logger=logger,
                on_progress=lambda st, data: event_listener({"stage": st, **data}) if event_listener else None,
            )
            raw_ply = Path(train_metrics.raw_ply_path)
            _record_result(res)
        elif (train_dir / "training_summary.json").is_file():
            sdata = json.loads((train_dir / "training_summary.json").read_text(encoding="utf-8"))
            train_metrics = TrainingMetrics(**{k: v for k, v in sdata.items() if k in TrainingMetrics.model_fields})
            raw_ply = Path(train_metrics.raw_ply_path)

        # Stage 11: Reconstruction Validation
        if start_idx <= _stage_index(StageName.VALIDATION):
            _check_cancel()
            _emit_stage(StageName.VALIDATION, "started")
            eval_report, res = run_validation_stage(
                dataset, raw_ply, eval_dir, cfg, app, pose_report=pose_report, logger=logger
            )
            _record_result(res)
        elif (eval_dir / "evaluation_report.json").is_file():
            eval_report = EvaluationReport.model_validate_json(
                (eval_dir / "evaluation_report.json").read_text(encoding="utf-8")
            )

        # Stage 13 (before export so GLB gets packaged into export_dir): Optional Mesh Generation
        if start_idx <= _stage_index(StageName.MESH_GENERATION):
            _check_cancel()
            _emit_stage(StageName.MESH_GENERATION, "started")
            mesh_artifacts, res = run_mesh_generation_stage(
                dataset, raw_ply, mesh_dir, cfg, app, logger=logger
            )
            _record_result(res)

        # Stage 12 & 14: Asset Export + Visualization Prep
        if start_idx <= _stage_index(StageName.ASSET_EXPORT):
            _check_cancel()
            _emit_stage(StageName.ASSET_EXPORT, "started")
            exported, res = run_export_stage(
                dataset, raw_ply, export_dir, cfg, app, mesh_artifacts=mesh_artifacts, logger=logger
            )
            _record_result(res)

        _emit_stage(StageName.VISUALIZATION_PREP, "completed", {"viewer_manifest": exported.get("viewer_manifest")})
        stage_timings[StageName.VISUALIZATION_PREP.value] = 0.0

        artifact_sizes = {
            k: Path(v).stat().st_size
            for k, v in exported.items()
            if Path(v).is_file()
        }

        manifest = ExperimentManifest(
            experiment_id=exp_id,
            project_id=project_id,
            run_id=rid,
            video_sha256=dataset.video_metadata.sha256 if dataset.video_metadata else "unknown",
            video_filename=dataset.video_metadata.filename if dataset.video_metadata else "unknown",
            config=cfg.model_dump(),
            algorithms={
                "frame_selector": cfg.frame_selector,
                "pose_backend": cfg.pose_backend,
                "colmap_feature": cfg.colmap_feature_type,
                "colmap_matcher": cfg.colmap_matcher_type,
                "colmap_mapper": cfg.colmap_mapper_type,
                "depth_backend": cfg.depth_backend if cfg.enable_dense else "none",
                "geometry_initializer": cfg.geometry_initializer,
                "gaussian_trainer": cfg.gaussian_trainer,
                "strategy": cfg.strategy,
                "absgrad": str(cfg.absgrad),
                "antialiased": str(cfg.antialiased),
                "mesh_method": cfg.mesh_method if cfg.enable_mesh else "none",
            },
            dependency_versions=collect_dependency_versions(app),
            selected_frame_ids=[f.frame_id for f in dataset.frames if f.split != "unselected"],
            train_frame_ids=[f.frame_id for f in dataset.frames if f.split == "train"],
            val_frame_ids=[f.frame_id for f in dataset.frames if f.split == "val"],
            stage_timings_sec=stage_timings,
            total_duration_sec=round(time.perf_counter() - t_pipeline_start, 3),
            pose_validation=pose_report,
            training_metrics=train_metrics,
            evaluation=eval_report,
            artifacts=exported,
            artifact_sizes_bytes=artifact_sizes,
            warnings=warnings,
            errors=errors,
        )
        save_experiment_manifest(manifest, run_dir, app.storage.experiments_dir)
        logger.emit(
            f"Pipeline completed in {manifest.total_duration_sec:.1f}s (experiment={exp_id})",
            stage="pipeline",
            data={"experiment_id": exp_id},
        )
        return manifest
    except Exception as exc:
        errors.append(str(exc))
        logger.emit(f"Pipeline failed: {exc}", level="ERROR", stage="pipeline")
        raise
    finally:
        logger.close()
