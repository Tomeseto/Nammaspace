from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from ..config.settings import AppSettings, PipelineConfig
from .contracts import (
    EvaluationReport,
    FrameRecord,
    PoseValidationReport,
    ReconstructionDataset,
    SpatialBlockSpec,
    TrainingMetrics,
)

ProgressCallback = Callable[[str, dict[str, Any]], None]


class FrameSelector(ABC):
    name: str = "base"

    @abstractmethod
    def select(
        self,
        frames: list[FrameRecord],
        config: PipelineConfig,
    ) -> list[FrameRecord]:
        """Select keyframes and assign deterministic train/val/unselected splits."""


class FeatureMatcher(ABC):
    name: str = "base"

    @abstractmethod
    def extract_and_match(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        """Produce a feature/match database or correspondence graph and return its path."""


class PoseEstimator(ABC):
    name: str = "base"

    @abstractmethod
    def estimate_poses(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[ReconstructionDataset, PoseValidationReport]:
        """Recover camera intrinsics, distortion, poses, and sparse points."""


class DepthEstimator(ABC):
    name: str = "base"

    @abstractmethod
    def estimate_depth(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> ReconstructionDataset:
        """Optionally estimate per-frame depth maps and fused dense points."""


class GeometryInitializer(ABC):
    name: str = "base"

    @abstractmethod
    def initialize_points(
        self,
        dataset: ReconstructionDataset,
        output_ply: Path,
        config: PipelineConfig,
    ) -> Path:
        """Prepare initial 3D point cloud PLY for Gaussian optimization."""


class GaussianTrainer(ABC):
    name: str = "base"

    @abstractmethod
    def train(
        self,
        dataset: ReconstructionDataset,
        init_ply: Path,
        output_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        resume_checkpoint: Path | None = None,
        cancel_flag: Callable[[], bool] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TrainingMetrics:
        """Train a Gaussian Splatting representation and return metrics + raw PLY path."""


class ScenePartitioner(ABC):
    name: str = "base"

    @abstractmethod
    def partition(
        self,
        dataset: ReconstructionDataset,
        config: PipelineConfig,
    ) -> list[SpatialBlockSpec]:
        """Partition scene into spatial blocks for single-room or multi-block training."""


class MeshGenerator(ABC):
    name: str = "base"

    @abstractmethod
    def generate_mesh(
        self,
        dataset: ReconstructionDataset,
        splat_ply: Path,
        output_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Extract surface mesh in the same world frame as the reconstruction dataset."""


class AssetExporter(ABC):
    name: str = "base"

    @abstractmethod
    def export(
        self,
        dataset: ReconstructionDataset,
        raw_ply: Path,
        export_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        mesh_artifacts: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        """Export viewer-ready assets (PLY, compressed PLY, SPZ, SOG, cameras, manifest)."""


class ReconstructionEvaluator(ABC):
    name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        dataset: ReconstructionDataset,
        raw_ply: Path,
        eval_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        pose_report: PoseValidationReport | None = None,
    ) -> EvaluationReport:
        """Compute quantitative visual & geometric metrics on held-out views."""
