from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import ReconstructionDataset, StageName, StageResult
from ..core.interfaces import MeshGenerator, ProgressCallback
from ..core.logging_utils import RunLogger
from ..core.transforms import transform_points
from .colmap_io import read_ply_vertices


def _load_filtered_splat_points(splat_ply: Path, opacity_thresh: float = 0.08, max_points: int = 350_000) -> tuple[np.ndarray, np.ndarray]:
    v = read_ply_vertices(splat_ply)
    xyz = np.column_stack([v["x"].astype(np.float64), v["y"].astype(np.float64), v["z"].astype(np.float64)])
    names = v.dtype.names or ()
    if "opacity" in names:
        logits = v["opacity"].astype(np.float64)
        opa = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        mask = opa >= opacity_thresh
    else:
        mask = np.ones(len(xyz), dtype=bool)

    if "f_dc_0" in names:
        C0 = 0.28209479177387814
        r = np.clip(v["f_dc_0"].astype(np.float64) * C0 + 0.5, 0.0, 1.0)
        g = np.clip(v["f_dc_1"].astype(np.float64) * C0 + 0.5, 0.0, 1.0)
        b = np.clip(v["f_dc_2"].astype(np.float64) * C0 + 0.5, 0.0, 1.0)
        rgb = np.column_stack([r, g, b])
    elif "red" in names:
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.float64) / 255.0
    else:
        rgb = np.full((len(xyz), 3), 0.7, dtype=np.float64)

    xyz = xyz[mask]
    rgb = rgb[mask]
    finite = np.all(np.isfinite(xyz), axis=1)
    xyz, rgb = xyz[finite], rgb[finite]
    if len(xyz) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(xyz), size=max_points, replace=False)
        xyz, rgb = xyz[idx], rgb[idx]
    return xyz, rgb


class Open3DMeshGenerator(MeshGenerator):
    """Generates a surface mesh in the canonical reconstruction frame and viewer-aligned GLB."""

    name = "open3d_poisson"

    def generate_mesh(
        self,
        dataset: ReconstructionDataset,
        splat_ply: Path,
        output_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        output_dir.mkdir(parents=True, exist_ok=True)
        # Prefer dense point cloud if present, otherwise filter confident splat centers
        dense_ply = Path(dataset.dense_points_ply) if dataset.dense_points_ply else None
        if dense_ply and dense_ply.is_file():
            pcd = o3d.io.read_point_cloud(str(dense_ply))
        else:
            max_pts = 1_200_000 if config.poisson_depth >= 9 else 350_000
            xyz, rgb = _load_filtered_splat_points(splat_ply, max_points=max_pts)
            if len(xyz) < 100 and dataset.sparse_points.ply_path and Path(dataset.sparse_points.ply_path).is_file():
                pcd = o3d.io.read_point_cloud(dataset.sparse_points.ply_path)
            else:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(xyz)
                pcd.colors = o3d.utility.Vector3dVector(rgb)

        if len(pcd.points) < 100:
            raise RuntimeError(f"Too few points ({len(pcd.points)}) to reconstruct surface mesh.")

        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(pcd.points) < 100:
            raise RuntimeError("Point cloud became too sparse after statistical outlier removal.")

        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.15, max_nn=30))
        pcd.orient_normals_consistent_tangent_plane(min(15, max(5, len(pcd.points) // 10)))

        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=config.poisson_depth
        )
        dens_np = np.asarray(densities)
        if len(dens_np) > 0:
            thresh = float(np.quantile(dens_np, 0.08))
            mesh.remove_vertices_by_mask(dens_np < thresh)

        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()

        canonical_ply = output_dir / "mesh_canonical.ply"
        o3d.io.write_triangle_mesh(str(canonical_ply), mesh)

        # Transform mesh into shared Three.js viewer coordinate frame so it aligns 1:1 with SplatMesh
        viewer_mat = np.asarray(dataset.scene_to_viewer_matrix, dtype=np.float64)
        viewer_mesh = o3d.geometry.TriangleMesh(mesh)
        verts = np.asarray(viewer_mesh.vertices, dtype=np.float64)
        viewer_mesh.vertices = o3d.utility.Vector3dVector(transform_points(verts, viewer_mat))
        viewer_mesh.compute_vertex_normals()

        # Optional floor-plane estimate via RANSAC on viewer Y-up coordinates
        floor_info: dict[str, Any] | None = None
        if len(viewer_mesh.vertices) >= 100:
            vpcd = o3d.geometry.PointCloud()
            vpcd.points = viewer_mesh.vertices
            try:
                plane_model, inliers = vpcd.segment_plane(distance_threshold=0.05, ransac_n=3, num_iterations=500)
                a, b, c, d = [float(x) for x in plane_model]
                if abs(b) > 0.75 and len(inliers) > 50:
                    floor_y = float(np.median(np.asarray(viewer_mesh.vertices)[inliers, 1]))
                    floor_info = {
                        "detected": True,
                        "plane_abcd": [a, b, c, d],
                        "floor_y_viewer": round(floor_y, 4),
                        "inlier_count": len(inliers),
                    }
            except Exception:
                floor_info = None

        viewer_glb = output_dir / "mesh_viewer.glb"
        o3d.io.write_triangle_mesh(str(viewer_glb), viewer_mesh)

        return {
            "method": self.name,
            "vertex_count": len(mesh.vertices),
            "triangle_count": len(mesh.triangles),
            "canonical_ply": str(canonical_ply.resolve()),
            "viewer_glb": str(viewer_glb.resolve()),
            "floor_plane": floor_info,
        }


def get_mesh_generator(name: str) -> MeshGenerator:
    if name in ("open3d_poisson", "open3d_tsdf"):
        return Open3DMeshGenerator()
    raise ValueError(f"Unsupported mesh generator '{name}'")


def run_mesh_generation_stage(
    dataset: ReconstructionDataset,
    raw_ply: Path,
    mesh_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    logger: RunLogger | None = None,
) -> tuple[dict[str, Any] | None, StageResult]:
    t0 = time.perf_counter()
    if not config.enable_mesh:
        return None, StageResult(
            stage=StageName.MESH_GENERATION,
            status="skipped",
            duration_sec=0.0,
            outputs={"reason": "enable_mesh=False"},
        )
    try:
        gen = get_mesh_generator(config.mesh_method)
        artifacts = gen.generate_mesh(dataset, raw_ply, mesh_dir, config, settings)
        dur = time.perf_counter() - t0
        if logger:
            logger.emit(
                f"Generated mesh ({artifacts['vertex_count']} vertices, {artifacts['triangle_count']} triangles)",
                stage=StageName.MESH_GENERATION.value,
                data=artifacts,
            )
        return artifacts, StageResult(
            stage=StageName.MESH_GENERATION,
            status="completed",
            duration_sec=dur,
            outputs=artifacts,
        )
    except Exception as exc:
        dur = time.perf_counter() - t0
        msg = f"Optional mesh generation failed ({exc}); splat output remains valid."
        if logger:
            logger.emit(msg, level="WARNING", stage=StageName.MESH_GENERATION.value)
        return None, StageResult(
            stage=StageName.MESH_GENERATION,
            status="skipped",
            duration_sec=dur,
            warnings=[msg],
        )
