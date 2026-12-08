from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config.settings import PipelineConfig
from ..core.contracts import ReconstructionDataset, StageName, StageResult
from ..core.interfaces import GeometryInitializer
from ..core.logging_utils import RunLogger
from .colmap_io import read_ply_vertices, write_ply_xyzrgb


def _load_ply_xyzrgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    v = read_ply_vertices(path)
    xyz = np.column_stack([v["x"].astype(np.float64), v["y"].astype(np.float64), v["z"].astype(np.float64)])
    names = v.dtype.names or ()
    if "red" in names:
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)
    return xyz, rgb


def _filter_spatial_outliers(xyz: np.ndarray, rgb: np.ndarray, z_thresh: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    if len(xyz) < 64:
        return xyz, rgb
    med = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - med, axis=1)
    mad = float(np.median(dist))
    if mad <= 1e-6:
        return xyz, rgb
    mask = dist <= (z_thresh * mad)
    if int(np.sum(mask)) < max(32, int(0.5 * len(xyz))):
        return xyz, rgb
    return xyz[mask], rgb[mask]


class SparseColmapInitializer(GeometryInitializer):
    name = "sparse_colmap"

    def initialize_points(
        self,
        dataset: ReconstructionDataset,
        output_ply: Path,
        config: PipelineConfig,
    ) -> Path:
        if not dataset.sparse_points.ply_path or not Path(dataset.sparse_points.ply_path).is_file():
            raise FileNotFoundError("Sparse COLMAP point cloud PLY not found")
        xyz, rgb = _load_ply_xyzrgb(Path(dataset.sparse_points.ply_path))
        xyz, rgb = _filter_spatial_outliers(xyz, rgb)
        scale = float(dataset.scale_calibration.scale_factor or 1.0)
        xyz = xyz * scale
        write_ply_xyzrgb(output_ply, xyz, rgb)
        return output_ply


class DenseFusedInitializer(GeometryInitializer):
    name = "dense_fused"

    def initialize_points(
        self,
        dataset: ReconstructionDataset,
        output_ply: Path,
        config: PipelineConfig,
    ) -> Path:
        dense_path = Path(dataset.dense_points_ply) if dataset.dense_points_ply else None
        if dense_path and dense_path.is_file():
            xyz, rgb = _load_ply_xyzrgb(dense_path)
            max_init = min(config.max_gaussians // 2, config.max_init_points)
            if len(xyz) > max_init:
                rng = np.random.default_rng(config.seed)
                idx = rng.choice(len(xyz), size=max_init, replace=False)
                xyz, rgb = xyz[idx], rgb[idx]
            xyz, rgb = _filter_spatial_outliers(xyz, rgb)
            scale = float(dataset.scale_calibration.scale_factor or 1.0)
            write_ply_xyzrgb(output_ply, xyz * scale, rgb)
            return output_ply
        return SparseColmapInitializer().initialize_points(dataset, output_ply, config)


def get_geometry_initializer(name: str) -> GeometryInitializer:
    if name == "sparse_colmap":
        return SparseColmapInitializer()
    if name == "dense_fused":
        return DenseFusedInitializer()
    raise ValueError(f"Unknown geometry initializer '{name}'")


def run_gaussian_init_stage(
    dataset: ReconstructionDataset,
    init_ply: Path,
    config: PipelineConfig,
    logger: RunLogger | None = None,
) -> tuple[Path, StageResult]:
    t0 = time.perf_counter()
    initializer = get_geometry_initializer(config.geometry_initializer)
    out = initializer.initialize_points(dataset, init_ply, config)
    xyz, _ = _load_ply_xyzrgb(out)
    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Initialized {len(xyz)} Gaussian seed points via '{initializer.name}'",
            stage=StageName.GAUSSIAN_INIT.value,
            data={"init_points": len(xyz), "path": str(out)},
        )
    return out, StageResult(
        stage=StageName.GAUSSIAN_INIT,
        status="completed",
        duration_sec=dur,
        outputs={"initializer": initializer.name, "init_points": len(xyz), "init_ply": str(out)},
    )
