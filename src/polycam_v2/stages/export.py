from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import ReconstructionDataset, StageName, StageResult
from ..core.interfaces import AssetExporter
from ..core.logging_utils import RunLogger
from ..core.transforms import opencv_cam_to_threejs_pose, transform_points
from .colmap_io import read_ply_vertices


def _run_splat_transform(bin_path: str, src_ply: Path, dst_path: Path, extra_args: list[str] | None = None) -> None:
    tmp = dst_path.with_name(f".tmp_{dst_path.name}")
    if tmp.exists():
        tmp.unlink()
    cmd = [bin_path, "-w", str(src_ply)]
    if extra_args:
        cmd.extend(extra_args)
    cmd.append(str(tmp))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not tmp.is_file():
        tail = (proc.stderr or proc.stdout or "")[-1000:]
        raise RuntimeError(f"splat-transform failed converting {src_ply.name} -> {dst_path.name}: {tail}")
    tmp.replace(dst_path)


def _export_cameras_and_sparse(dataset: ReconstructionDataset, export_dir: Path) -> tuple[Path, Path]:
    viewer_mat = np.asarray(dataset.scene_to_viewer_matrix, dtype=np.float64)
    cam_entries: list[dict[str, Any]] = []
    for frame in dataset.frames:
        if not frame.pose or not frame.pose.registered or frame.pose.cam_to_world is None:
            continue
        c2w = np.asarray(frame.pose.cam_to_world, dtype=np.float64)
        three_mat = opencv_cam_to_threejs_pose(c2w, viewer_mat)
        cam_intr = dataset.cameras.get(frame.camera_id) if frame.camera_id is not None else None
        cam_entries.append(
            {
                "frame_id": frame.frame_id,
                "index": frame.index,
                "timestamp_sec": frame.timestamp_sec,
                "split": frame.split,
                "world_to_cam": frame.pose.world_to_cam,
                "cam_to_world": frame.pose.cam_to_world,
                "viewer_matrix": three_mat.tolist(),
                "intrinsics": cam_intr.model_dump() if cam_intr else None,
            }
        )

    cameras_json = export_dir / "cameras.json"
    cameras_json.write_text(json.dumps({"cameras": cam_entries}, indent=2), encoding="utf-8")

    sparse_json = export_dir / "sparse_points_viewer.json"
    positions_list: list[list[float]] = []
    colors_list: list[list[int]] = []
    if dataset.sparse_points.ply_path and Path(dataset.sparse_points.ply_path).is_file():
        v = read_ply_vertices(Path(dataset.sparse_points.ply_path))
        xyz = np.column_stack([v["x"].astype(np.float64), v["y"].astype(np.float64), v["z"].astype(np.float64)])
        xyz_viewer = transform_points(xyz, viewer_mat)
        if "red" in (v.dtype.names or ()):
            rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)
        else:
            rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)
        if len(xyz_viewer) > 100_000:
            step = max(1, len(xyz_viewer) // 100_000)
            xyz_viewer = xyz_viewer[::step]
            rgb = rgb[::step]
        positions_list = np.round(xyz_viewer, 5).tolist()
        colors_list = rgb.tolist()

    sparse_json.write_text(
        json.dumps({"count": len(positions_list), "positions": positions_list, "colors": colors_list}),
        encoding="utf-8",
    )
    return cameras_json, sparse_json


class SplatExporter(AssetExporter):
    name = "splat_exporter"

    def export(
        self,
        dataset: ReconstructionDataset,
        raw_ply: Path,
        export_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        mesh_artifacts: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        export_dir.mkdir(parents=True, exist_ok=True)
        exported: dict[str, str] = {}

        if not raw_ply.is_file():
            raise FileNotFoundError(f"Trained PLY not found: {raw_ply}")

        canonical_ply = export_dir / "model.ply"
        if raw_ply.resolve() != canonical_ply.resolve():
            if config.cleanup_intermediates:
                canonical_ply.unlink(missing_ok=True)
                try:
                    os.link(raw_ply, canonical_ply)
                except OSError:
                    shutil.copy2(raw_ply, canonical_ply)
            else:
                shutil.copy2(raw_ply, canonical_ply)
        exported["ply"] = str(canonical_ply.resolve())

        comp_src = raw_ply.parent / "model.compressed.ply"
        if "ply_compressed" in config.export_formats and comp_src.is_file():
            comp_dst = export_dir / "model.compressed.ply"
            if comp_src.resolve() != comp_dst.resolve():
                if config.cleanup_intermediates:
                    comp_dst.unlink(missing_ok=True)
                    try:
                        os.link(comp_src, comp_dst)
                    except OSError:
                        shutil.copy2(comp_src, comp_dst)
                else:
                    shutil.copy2(comp_src, comp_dst)
            exported["ply_compressed"] = str(comp_dst.resolve())

        st_bin = settings.tools.splat_transform_bin
        if st_bin:
            if "spz" in config.export_formats:
                spz_dst = export_dir / "model.spz"
                _run_splat_transform(st_bin, canonical_ply, spz_dst, extra_args=["--filter-nan"])
                exported["spz"] = str(spz_dst.resolve())
            if "sog" in config.export_formats:
                sog_dst = export_dir / "model.sog"
                _run_splat_transform(st_bin, canonical_ply, sog_dst, extra_args=["--filter-nan", "-g", "cpu"])
                exported["sog"] = str(sog_dst.resolve())

        cameras_json, sparse_json = _export_cameras_and_sparse(dataset, export_dir)
        exported["cameras_json"] = str(cameras_json.resolve())
        exported["sparse_points_json"] = str(sparse_json.resolve())

        if mesh_artifacts and mesh_artifacts.get("viewer_glb") and Path(mesh_artifacts["viewer_glb"]).is_file():
            glb_dst = export_dir / "mesh_viewer.glb"
            shutil.copy2(mesh_artifacts["viewer_glb"], glb_dst)
            exported["mesh_glb"] = str(glb_dst.resolve())
        if mesh_artifacts and mesh_artifacts.get("canonical_ply") and Path(mesh_artifacts["canonical_ply"]).is_file():
            m_ply = export_dir / "mesh_canonical.ply"
            shutil.copy2(mesh_artifacts["canonical_ply"], m_ply)
            exported["mesh_ply"] = str(m_ply.resolve())

        v_ply = read_ply_vertices(canonical_ply)
        num_gaussians = len(v_ply)
        manifest = {
            "schema_version": "1.0.0",
            "dataset_id": dataset.dataset_id,
            "project_id": dataset.project_id,
            "run_id": dataset.run_id,
            "coordinate_convention": dataset.coordinate_convention.value,
            "viewer_coordinate_convention": dataset.viewer_coordinate_convention.value,
            "scene_to_viewer_matrix": dataset.scene_to_viewer_matrix,
            "scale_calibration": dataset.scale_calibration.model_dump(),
            "num_gaussians": num_gaussians,
            "assets": {k: Path(v).name for k, v in exported.items()},
            "floor_plane": mesh_artifacts.get("floor_plane") if mesh_artifacts else None,
        }
        manifest_path = export_dir / "viewer_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        exported["viewer_manifest"] = str(manifest_path.resolve())
        return exported


def run_export_stage(
    dataset: ReconstructionDataset,
    raw_ply: Path,
    export_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    mesh_artifacts: dict[str, Any] | None = None,
    logger: RunLogger | None = None,
) -> tuple[dict[str, str], StageResult]:
    t0 = time.perf_counter()
    exporter = SplatExporter()
    warnings: list[str] = []
    if ("spz" in config.export_formats or "sog" in config.export_formats) and not settings.tools.splat_transform_bin:
        warnings.append(
            "splat-transform CLI not found; .spz/.sog conversion skipped (PLY and compressed PLY still exported)."
        )
    exported = exporter.export(dataset, raw_ply, export_dir, config, settings, mesh_artifacts=mesh_artifacts)
    dur = time.perf_counter() - t0
    if logger:
        for w in warnings:
            logger.emit(w, level="WARNING", stage=StageName.ASSET_EXPORT.value)
        logger.emit(
            f"Exported assets: {sorted(exported.keys())}",
            stage=StageName.ASSET_EXPORT.value,
            data={"assets": exported},
        )
    return exported, StageResult(
        stage=StageName.ASSET_EXPORT,
        status="completed",
        duration_sec=dur,
        outputs=exported,
        warnings=warnings,
    )
