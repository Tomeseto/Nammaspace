from __future__ import annotations

import shutil
import time
from pathlib import Path

from ..config.hardware import get_cached_resource_budget
from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import ReconstructionDataset, StageName, StageResult
from ..core.interfaces import DepthEstimator, ProgressCallback
from ..core.logging_utils import RunLogger
from .pose_estimate import _run_colmap


class NoOpDepthEstimator(DepthEstimator):
    name = "none"

    def estimate_depth(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> ReconstructionDataset:
        return dataset


class ColmapMvsDepthEstimator(DepthEstimator):
    """Optional COLMAP PatchMatch MVS dense depth + stereo fusion (BSD-3-Clause)."""

    name = "colmap_mvs"

    def estimate_depth(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> ReconstructionDataset:
        colmap_bin = settings.tools.colmap_bin
        if not colmap_bin:
            raise RuntimeError("COLMAP binary required for colmap_mvs dense geometry.")

        sfm_dir = work_dir.parent / "sfm"
        images_dir = sfm_dir / "images"
        sparse_model = sfm_dir / "sparse_txt"
        if not sparse_model.is_dir():
            sparse_candidates = sorted((sfm_dir / "sparse").iterdir())
            if not sparse_candidates:
                raise RuntimeError("Sparse COLMAP model missing before dense reconstruction.")
            sparse_model = sparse_candidates[0]

        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)

        budget = get_cached_resource_budget()
        threads = str(config.cpu_threads or budget.colmap_threads)
        dense_edge = min(config.working_max_edge, config.dense_max_image_size)
        cache_gb = str(max(4, min(32, int(budget.ram_budget_gb * 0.6))))

        if on_progress:
            on_progress("dense_geometry", {"substage": "image_undistorter", "max_image_size": dense_edge})

        undist_args = [
            "image_undistorter",
            "--image_path",
            str(images_dir),
            "--input_path",
            str(sparse_model),
            "--output_path",
            str(work_dir),
            "--output_type",
            "COLMAP",
            "--copy_policy",
            "HARD_LINK",
            "--num_threads",
            threads,
            "--max_image_size",
            str(dense_edge),
        ]
        if config.dense_max_views is not None:
            undist_args.extend(["--num_patch_match_src_images", str(min(10, max(4, config.dense_max_views // 16)))])
        _run_colmap(undist_args, colmap_bin)

        if on_progress:
            on_progress("dense_geometry", {"substage": "patch_match_stereo", "max_image_size": dense_edge})

        pm_args = [
            "patch_match_stereo",
            "--workspace_path",
            str(work_dir),
            "--workspace_format",
            "COLMAP",
            "--PatchMatchStereo.geom_consistency",
            "true",
            "--PatchMatchStereo.max_image_size",
            str(dense_edge),
            "--PatchMatchStereo.cache_size",
            cache_gb,
            "--PatchMatchStereo.num_threads",
            threads,
        ]
        if config.colmap_use_gpu:
            pm_args.extend(["--PatchMatchStereo.gpu_index", "0"])
        _run_colmap(pm_args, colmap_bin)

        if on_progress:
            on_progress("dense_geometry", {"substage": "stereo_fusion"})

        fused_ply = work_dir / "fused.ply"
        _run_colmap(
            [
                "stereo_fusion",
                "--workspace_path",
                str(work_dir),
                "--workspace_format",
                "COLMAP",
                "--input_type",
                "geometric",
                "--StereoFusion.num_threads",
                threads,
                "--StereoFusion.cache_size",
                cache_gb,
                "--output_path",
                str(fused_ply),
            ],
            colmap_bin,
        )

        if fused_ply.is_file():
            dataset.dense_points_ply = str(fused_ply.resolve())
            if config.cleanup_intermediates:
                for transient in ("stereo", "images"):
                    tdir = work_dir / transient
                    if tdir.is_dir():
                        shutil.rmtree(tdir, ignore_errors=True)
        return dataset


def get_depth_estimator(name: str) -> DepthEstimator:
    if name == "none":
        return NoOpDepthEstimator()
    if name == "colmap_mvs":
        return ColmapMvsDepthEstimator()
    raise ValueError(f"Unknown depth backend '{name}'. Available: ['none', 'colmap_mvs']")


def run_dense_geometry_stage(
    dataset: ReconstructionDataset,
    dense_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    logger: RunLogger | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[ReconstructionDataset, StageResult]:
    t0 = time.perf_counter()
    if not config.enable_dense or config.depth_backend == "none":
        return dataset, StageResult(
            stage=StageName.DENSE_GEOMETRY,
            status="skipped",
            duration_sec=0.0,
            outputs={"reason": "enable_dense=False"},
        )

    estimator = get_depth_estimator(config.depth_backend)
    try:
        dataset = estimator.estimate_depth(dataset, dense_dir, config, settings, on_progress=on_progress)
        dur = time.perf_counter() - t0
        if logger:
            logger.emit(
                f"Dense geometry complete via {estimator.name}: {dataset.dense_points_ply}",
                stage=StageName.DENSE_GEOMETRY.value,
            )
        return dataset, StageResult(
            stage=StageName.DENSE_GEOMETRY,
            status="completed",
            duration_sec=dur,
            outputs={"backend": estimator.name, "dense_points_ply": dataset.dense_points_ply},
        )
    except Exception as exc:
        dur = time.perf_counter() - t0
        # Section 11: do not allow experimental/dense models to block primary reconstruction
        msg = f"Optional dense geometry failed ({exc}); continuing with sparse geometry."
        if logger:
            logger.emit(msg, level="WARNING", stage=StageName.DENSE_GEOMETRY.value)
        return dataset, StageResult(
            stage=StageName.DENSE_GEOMETRY,
            status="skipped",
            duration_sec=dur,
            warnings=[msg],
        )
