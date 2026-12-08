from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from .hardware import (
    HardwareProfile,
    ResourceBudget,
    compute_resource_budget,
    default_vram_limit_gb,
    detect_hardware_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_storage_root() -> Path:
    env_dir = os.environ.get("POLYCAM_STORAGE_DIR")
    if env_dir:
        return Path(os.path.expandvars(env_dir)).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return (Path(local_app_data) / "PolycamV2" / "storage").resolve()
    return (Path.home() / ".polycam_v2" / "storage").resolve()


class StorageConfig(BaseModel):
    """Configurable filesystem roots so large artifacts never pollute Git or OneDrive sync."""

    root_dir: Path = Field(default_factory=_default_storage_root)
    videos_dir: Path | None = None
    frames_dir: Path | None = None
    datasets_dir: Path | None = None
    checkpoints_dir: Path | None = None
    models_dir: Path | None = None
    temp_dir: Path | None = None
    experiments_dir: Path | None = None
    db_path: Path | None = None

    def model_post_init(self, __context: Any) -> None:
        self.root_dir = Path(os.path.expandvars(str(self.root_dir))).expanduser().resolve()
        defaults = {
            "videos_dir": self.root_dir / "videos",
            "frames_dir": self.root_dir / "frames",
            "datasets_dir": self.root_dir / "datasets",
            "checkpoints_dir": self.root_dir / "checkpoints",
            "models_dir": self.root_dir / "models",
            "temp_dir": self.root_dir / "temp",
            "experiments_dir": self.root_dir / "experiments",
            "db_path": self.root_dir / "polycam_v2.db",
        }
        for field_name, default_val in defaults.items():
            current = getattr(self, field_name)
            if current is None:
                setattr(self, field_name, default_val)
            else:
                setattr(
                    self,
                    field_name,
                    Path(os.path.expandvars(str(current))).expanduser().resolve(),
                )

    def ensure_dirs(self) -> None:
        for path_attr in (
            "root_dir",
            "videos_dir",
            "frames_dir",
            "datasets_dir",
            "checkpoints_dir",
            "models_dir",
            "temp_dir",
            "experiments_dir",
        ):
            p = getattr(self, path_attr)
            if p is not None:
                p.mkdir(parents=True, exist_ok=True)
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)


class ToolPaths(BaseModel):
    """Resolved external CLI and isolated Python environment paths."""

    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None
    colmap_bin: str | None = None
    splat_python: str | None = None
    openmvs_dir: str | None = None
    splat_transform_bin: str | None = None
    vocab_tree_path: str | None = None


class PipelineConfig(BaseModel):
    """Complete reproducible configuration for a reconstruction run."""

    preset: str = "balanced"
    target_fps: float = Field(default=2.5, gt=0.05, le=60.0)
    max_frames: int = Field(default=150, ge=8, le=5000)
    max_candidate_frames: int | None = Field(default=None, ge=30, le=15000)
    extract_full_res: bool = True
    working_max_edge: int = Field(default=1280, ge=256, le=4096)
    decode_mode: Literal["auto", "nvdec", "cpu"] = "auto"
    cpu_threads: int | None = Field(default=None, ge=1, le=64)
    jpeg_quality: int = Field(default=95, ge=75, le=100)

    # Frame selection
    frame_selector: Literal["uniform", "quality_aware"] = "quality_aware"
    min_sharpness: float = Field(default=25.0, ge=0.0)
    max_duplicate_similarity: float = Field(default=0.96, ge=0.5, le=1.0)

    # Pose estimation / SfM
    pose_backend: Literal["colmap", "colmap_global"] = "colmap"
    colmap_feature_type: Literal["SIFT", "ALIKED"] = "SIFT"
    colmap_matcher_type: Literal[
        "sequential",
        "exhaustive",
        "vocab_tree",
        "sift_lightglue",
        "aliked_lightglue",
    ] = "sequential"
    colmap_mapper_type: Literal["incremental", "global"] = "incremental"
    camera_model: Literal["SIMPLE_RADIAL", "RADIAL", "OPENCV", "PINHOLE"] = "OPENCV"
    single_camera: bool = True
    colmap_use_gpu: bool = True
    colmap_max_num_features: int = Field(default=8192, ge=1024, le=32768)
    colmap_ba_use_gpu: bool = True
    colmap_ba_global_max_iterations: int = Field(default=50, ge=10, le=200)
    colmap_guided_matching: bool = False
    reuse_sfm_cache: bool = True
    loop_closure_overlap: int = Field(default=12, ge=3, le=50)
    min_registered_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    max_reprojection_error_px: float = Field(default=2.5, gt=0.1, le=20.0)

    # Optional dense / depth
    enable_dense: bool = False
    depth_backend: Literal["none", "colmap_mvs"] = "none"
    dense_max_image_size: int = Field(default=1600, ge=512, le=4096)
    dense_max_views: int | None = Field(default=None, ge=16, le=2000)

    # Storage budget & cleanup
    copy_source_video: bool = True
    storage_budget_gb: float | None = Field(default=None, ge=1.0, le=500.0)
    cleanup_intermediates: bool = False
    keep_last_checkpoints: int = Field(default=3, ge=1, le=50)

    # Gaussian training
    gaussian_trainer: Literal["gsplat"] = "gsplat"
    geometry_initializer: Literal["sparse_colmap", "dense_fused"] = "sparse_colmap"
    max_init_points: int = Field(default=1_500_000, ge=10_000, le=6_000_000)
    training_resolution: int = Field(default=1024, ge=256, le=4096)
    iterations: int = Field(default=7000, ge=100, le=200000)
    max_gaussians: int = Field(default=900000, ge=1000, le=12000000)
    strategy: Literal["default", "mcmc"] = "default"
    absgrad: bool = False
    antialiased: bool = True
    sh_degree: int = Field(default=1, ge=0, le=3)
    checkpoint_every: int = Field(default=1000, ge=100, le=20000)
    vram_limit_gb: float = Field(default_factory=default_vram_limit_gb, ge=1.0, le=96.0)
    oom_auto_retry: bool = True
    image_cache_mode: Literal["auto", "gpu_uint8", "cpu_pinned", "disk"] = "auto"
    enable_tf32: bool = True
    packed: bool = True
    progressive_resolution: bool = False
    progressive_schedule: list[float] = Field(default_factory=lambda: [0.5, 0.75, 1.0])
    seed: int = 42

    # Validation & splits
    heldout_stride: int = Field(default=8, ge=0, le=50)

    # Export & Mesh
    export_formats: list[Literal["ply", "ply_compressed", "spz", "sog"]] = Field(
        default_factory=lambda: ["ply", "ply_compressed", "spz"]
    )
    enable_mesh: bool = True
    mesh_method: Literal["open3d_poisson", "open3d_tsdf", "openmvs"] = "open3d_poisson"
    poisson_depth: int = Field(default=8, ge=5, le=12)

    # Spatial partitioning (for future multi-block large scenes)
    spatial_block_size: float | None = None
    spatial_block_overlap: float = Field(default=0.25, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def _enforce_storage_budget(self) -> "PipelineConfig":
        if self.storage_budget_gb is not None and self.storage_budget_gb <= 12.0:
            self.copy_source_video = False
            self.cleanup_intermediates = True
            self.keep_last_checkpoints = 1
            if self.dense_max_views is None or self.dense_max_views > 180:
                self.dense_max_views = 180
            if self.dense_max_image_size > 960:
                self.dense_max_image_size = 960
        return self


class AppSettings(BaseModel):
    storage: StorageConfig = Field(default_factory=StorageConfig)
    tools: ToolPaths = Field(default_factory=ToolPaths)
    hardware: HardwareProfile = Field(default_factory=detect_hardware_profile)
    budget: ResourceBudget = Field(default_factory=compute_resource_budget)
    repo_root: Path = REPO_ROOT


def load_presets(presets_path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = presets_path or (REPO_ROOT / "config" / "presets.json")
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return dict(data.get("presets", {}))


def get_preset_config(preset_name: str = "balanced", **overrides: Any) -> PipelineConfig:
    presets = load_presets()
    base: dict[str, Any] = {}
    if preset_name in presets:
        raw_preset = presets[preset_name]
        base = {
            k: v
            for k, v in raw_preset.items()
            if k not in ("description", "dynamic_hardware_scaling")
        }
        base["preset"] = preset_name
        if raw_preset.get("dynamic_hardware_scaling"):
            budget = compute_resource_budget(detect_hardware_profile())
            base.setdefault("vram_limit_gb", budget.vram_budget_gb)
            base.setdefault("image_cache_mode", budget.recommended_image_cache_mode)
            base.setdefault("cpu_threads", budget.cpu_workers_compute)
            if budget.vram_budget_gb >= 16.0:
                base["training_resolution"] = max(int(base.get("training_resolution", 2560)), 3840)
                base["max_gaussians"] = max(int(base.get("max_gaussians", 6_000_000)), min(8_000_000, budget.max_safe_gaussians))
            elif budget.vram_budget_gb >= 10.0:
                base["training_resolution"] = min(int(base.get("training_resolution", 1920)), 2160)
                base["max_gaussians"] = min(int(base.get("max_gaussians", 3_500_000)), 3_500_000)
            else:
                base["training_resolution"] = min(int(base.get("training_resolution", 1280)), 1280)
                base["max_gaussians"] = min(int(base.get("max_gaussians", 1_400_000)), 1_400_000)
    for k, v in overrides.items():
        if v is not None:
            base[k] = v
    return PipelineConfig(**base)


def _first_existing_file(candidates: list[Path | str | None]) -> str | None:
    for item in candidates:
        if not item:
            continue
        p = Path(os.path.expandvars(str(item))).expanduser()
        if p.is_file():
            return str(p.resolve())
    return None


def _first_existing_dir(candidates: list[Path | str | None]) -> str | None:
    for item in candidates:
        if not item:
            continue
        p = Path(os.path.expandvars(str(item))).expanduser()
        if p.is_dir():
            return str(p.resolve())
    return None


def _discover_tools(local_cfg: dict[str, Any]) -> ToolPaths:
    local_tools_dir = REPO_ROOT / "tools"
    sibling_namma_tools = REPO_ROOT.parent / "NammaSpace" / "tools"
    appdata_tools = Path(os.environ.get("LOCALAPPDATA", "")) / "PolycamV2" / "tools"

    ffmpeg_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_FFMPEG_BIN"),
        local_cfg.get("ffmpeg_bin"),
        shutil.which("ffmpeg"),
        local_tools_dir / "ffmpeg" / "bin" / "ffmpeg.exe",
        appdata_tools / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for root in (local_tools_dir, appdata_tools, sibling_namma_tools):
        if root.is_dir():
            ffmpeg_candidates.extend(sorted(root.glob("ffmpeg*/**/ffmpeg.exe")))

    ffprobe_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_FFPROBE_BIN"),
        local_cfg.get("ffprobe_bin"),
        shutil.which("ffprobe"),
    ]
    for root in (local_tools_dir, appdata_tools, sibling_namma_tools):
        if root.is_dir():
            ffprobe_candidates.extend(sorted(root.glob("ffmpeg*/**/ffprobe.exe")))

    colmap_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_COLMAP_BIN"),
        local_cfg.get("colmap_bin"),
        local_tools_dir / "colmap-cuda" / "bin" / "colmap.exe",
        local_tools_dir / "colmap" / "bin" / "colmap.exe",
        appdata_tools / "colmap-cuda" / "bin" / "colmap.exe",
        shutil.which("colmap"),
        sibling_namma_tools / "colmap-4.2.1-cuda" / "bin" / "colmap.exe",
        sibling_namma_tools / "colmap-4.2.1-nocuda" / "bin" / "colmap.exe",
    ]

    splat_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_SPLAT_PYTHON"),
        local_cfg.get("splat_python"),
        REPO_ROOT / ".splat-venv" / "Scripts" / "python.exe",
        local_tools_dir / "splat-env" / "Scripts" / "python.exe",
        appdata_tools / "splat-env" / "Scripts" / "python.exe",
        sibling_namma_tools / "splat-env" / "Scripts" / "python.exe",
    ]

    openmvs_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_OPENMVS_DIR"),
        local_cfg.get("openmvs_dir"),
        local_tools_dir / "openmvs",
        appdata_tools / "openmvs",
        sibling_namma_tools / "openmvs-2.4.0-cuda",
        sibling_namma_tools / "openmvs-2.4.0",
    ]

    splat_transform_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_SPLAT_TRANSFORM_BIN"),
        local_cfg.get("splat_transform_bin"),
        REPO_ROOT / "frontend" / "node_modules" / ".bin" / "splat-transform.cmd",
        REPO_ROOT / "frontend" / "node_modules" / ".bin" / "splat-transform",
        shutil.which("splat-transform"),
    ]

    vocab_candidates: list[Path | str | None] = [
        os.environ.get("POLYCAM_VOCAB_TREE"),
        local_cfg.get("vocab_tree_path"),
    ]
    for root in (local_tools_dir, appdata_tools, sibling_namma_tools):
        if root.is_dir():
            vocab_candidates.extend(sorted(root.glob("colmap-vocab/*.bin")))

    return ToolPaths(
        ffmpeg_bin=_first_existing_file(ffmpeg_candidates),
        ffprobe_bin=_first_existing_file(ffprobe_candidates),
        colmap_bin=_first_existing_file(colmap_candidates),
        splat_python=_first_existing_file(splat_candidates),
        openmvs_dir=_first_existing_dir(openmvs_candidates),
        splat_transform_bin=_first_existing_file(splat_transform_candidates),
        vocab_tree_path=_first_existing_file(vocab_candidates),
    )


def resolve_settings(storage_dir: Path | str | None = None) -> AppSettings:
    """Resolve storage paths and external tool binaries from env, local config, and defaults."""
    local_cfg_path = REPO_ROOT / "config" / "local_tools.json"
    local_cfg: dict[str, Any] = {}
    if local_cfg_path.exists():
        local_cfg = json.loads(local_cfg_path.read_text(encoding="utf-8"))

    storage_kwargs: dict[str, Any] = {}
    if storage_dir is not None:
        storage_kwargs["root_dir"] = Path(storage_dir)
    elif local_cfg.get("storage_dir"):
        storage_kwargs["root_dir"] = Path(local_cfg["storage_dir"])

    for key in ("videos_dir", "frames_dir", "datasets_dir", "checkpoints_dir", "models_dir", "temp_dir", "experiments_dir", "db_path"):
        env_key = f"POLYCAM_{key.upper()}"
        if os.environ.get(env_key):
            storage_kwargs[key] = Path(os.environ[env_key])
        elif local_cfg.get(key):
            storage_kwargs[key] = Path(local_cfg[key])

    storage = StorageConfig(**storage_kwargs)
    storage.ensure_dirs()
    tools = _discover_tools(local_cfg)
    hardware = detect_hardware_profile(storage.root_dir)
    budget = compute_resource_budget(hardware)
    return AppSettings(storage=storage, tools=tools, hardware=hardware, budget=budget)
