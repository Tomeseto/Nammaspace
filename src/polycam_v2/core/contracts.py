from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CoordinateConvention(str, Enum):
    OPENCV_COLMAP_Y_DOWN = "OPENCV_COLMAP_Y_DOWN"
    THREEJS_Y_UP = "THREEJS_Y_UP"


class StageName(str, Enum):
    VIDEO_INGEST = "video_ingest"
    VIDEO_METADATA = "video_metadata"
    FRAME_EXTRACT = "frame_extract"
    FRAME_QUALITY = "frame_quality"
    KEYFRAME_SELECT = "keyframe_select"
    POSE_ESTIMATE = "pose_estimate"
    SPARSE_GEOMETRY = "sparse_geometry"
    DENSE_GEOMETRY = "dense_geometry"
    GAUSSIAN_INIT = "gaussian_init"
    GAUSSIAN_TRAIN = "gaussian_train"
    VALIDATION = "validation"
    ASSET_EXPORT = "asset_export"
    MESH_GENERATION = "mesh_generation"
    VISUALIZATION_PREP = "visualization_prep"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoMetadata(BaseModel):
    filename: str
    file_size_bytes: int
    sha256: str
    container_format: str
    codec_name: str
    width: int
    height: int
    display_width: int
    display_height: int
    rotation_deg: int = 0
    fps: float
    avg_fps: float
    duration_sec: float
    estimated_frame_count: int
    pix_fmt: str = ""
    bit_rate: int | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    tags: dict[str, Any] = Field(default_factory=dict)


class CameraIntrinsics(BaseModel):
    camera_id: int
    model: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_params: list[float] = Field(default_factory=list)
    colmap_params: list[float] = Field(default_factory=list)


class FrameQualityMetrics(BaseModel):
    sharpness_laplacian: float
    motion_blur_score: float
    mean_brightness: float
    underexposed_pct: float
    overexposed_pct: float
    duplicate_score: float = 0.0
    overlap_score: float = 1.0
    optical_flow_px: float = 0.0
    quality_score: float = 0.0
    accepted: bool = True
    rejection_reason: str | None = None


class CameraPose(BaseModel):
    registered: bool = False
    world_to_cam: list[list[float]] | None = None
    cam_to_world: list[list[float]] | None = None
    reprojection_error_px: float | None = None


class FrameRecord(BaseModel):
    frame_id: str
    index: int
    timestamp_sec: float
    source_image_path: str
    working_image_path: str | None = None
    width: int
    height: int
    working_width: int | None = None
    working_height: int | None = None
    camera_id: int | None = None
    split: Literal["train", "val", "unselected"] = "unselected"
    quality: FrameQualityMetrics | None = None
    pose: CameraPose | None = None
    depth_map_path: str | None = None


class SparsePointCloudInfo(BaseModel):
    count: int = 0
    ply_path: str | None = None
    bounds_min: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    bounds_max: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    centroid: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    mean_reprojection_error_px: float | None = None
    num_components: int = 0
    registration_ratio: float = 0.0


class ScaleCalibration(BaseModel):
    is_metric: bool = False
    scale_factor: float = 1.0
    method: str = "uncalibrated_monocular"
    reference_distance_m: float | None = None
    measured_distance_units: float | None = None
    note: str = "Monocular SfM scale is arbitrary unless calibrated against a known physical reference."


class SpatialBlockSpec(BaseModel):
    block_id: str
    bounds_min: list[float]
    bounds_max: list[float]
    overlap_margin: float = 0.0
    frame_ids: list[str] = Field(default_factory=list)


class ReconstructionDataset(BaseModel):
    schema_version: str = "1.0.0"
    dataset_id: str
    project_id: str
    run_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    coordinate_convention: CoordinateConvention = CoordinateConvention.OPENCV_COLMAP_Y_DOWN
    viewer_coordinate_convention: CoordinateConvention = CoordinateConvention.THREEJS_Y_UP
    scene_to_viewer_matrix: list[list[float]] = Field(
        default_factory=lambda: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    video_metadata: VideoMetadata | None = None
    scale_calibration: ScaleCalibration = Field(default_factory=ScaleCalibration)
    cameras: dict[int, CameraIntrinsics] = Field(default_factory=dict)
    working_cameras: dict[int, CameraIntrinsics] = Field(default_factory=dict)
    frames: list[FrameRecord] = Field(default_factory=list)
    sparse_points: SparsePointCloudInfo = Field(default_factory=SparsePointCloudInfo)
    dense_points_ply: str | None = None
    spatial_blocks: list[SpatialBlockSpec] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    severity: Literal["info", "warning", "error"]
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class PoseValidationReport(BaseModel):
    valid: bool
    selected_frames: int
    registered_frames: int
    registration_ratio: float
    num_components: int
    mean_reprojection_error_px: float
    median_reprojection_error_px: float
    median_baseline_units: float
    max_step_jump_ratio: float
    trajectory_length_units: float
    issues: list[ValidationIssue] = Field(default_factory=list)


class TrainingMetrics(BaseModel):
    trainer: str
    strategy: str
    iterations_completed: int
    final_loss: float
    final_l1_loss: float | None = None
    final_ssim_loss: float | None = None
    train_psnr_est: float | None = None
    num_gaussians: int
    peak_vram_mb: float
    duration_sec: float
    iter_per_sec: float | None = None
    image_cache_mode: str | None = None
    resumed_from_checkpoint: str | None = None
    checkpoints: list[str] = Field(default_factory=list)
    oom_events: int = 0
    fallbacks: list[str] = Field(default_factory=list)
    raw_ply_path: str
    history: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    eval_split: Literal["val", "train_fallback"]
    num_eval_views: int
    psnr_mean: float | None = None
    ssim_mean: float | None = None
    lpips_mean: float | None = None
    registration_ratio: float
    mean_reprojection_error_px: float | None = None
    num_gaussians: int
    low_opacity_floater_pct: float | None = None
    high_opacity_pct: float | None = None
    scale_outlier_pct: float | None = None
    rendered_views: list[dict[str, Any]] = Field(default_factory=list)
    visual_rubric_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "sharpness_fine_details": 0.25,
            "absence_of_floaters_streaks": 0.20,
            "geometry_accuracy": 0.20,
            "walkthrough_consistency": 0.15,
            "surface_completeness": 0.10,
            "rendering_performance": 0.05,
            "color_consistency": 0.05,
        }
    )
    warnings: list[str] = Field(default_factory=list)


class StageResult(BaseModel):
    stage: StageName
    status: Literal["completed", "skipped", "failed"]
    duration_sec: float
    outputs: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class ExperimentManifest(BaseModel):
    experiment_id: str
    project_id: str
    run_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    video_sha256: str
    video_filename: str
    config: dict[str, Any]
    algorithms: dict[str, str]
    dependency_versions: dict[str, str]
    selected_frame_ids: list[str]
    train_frame_ids: list[str]
    val_frame_ids: list[str]
    stage_timings_sec: dict[str, float] = Field(default_factory=dict)
    total_duration_sec: float = 0.0
    pose_validation: PoseValidationReport | None = None
    training_metrics: TrainingMetrics | None = None
    evaluation: EvaluationReport | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    artifact_sizes_bytes: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
