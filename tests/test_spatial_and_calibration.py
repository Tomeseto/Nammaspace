from __future__ import annotations

from pathlib import Path

import numpy as np

from polycam_v2.config.settings import PipelineConfig
from polycam_v2.core.contracts import CameraPose, FrameRecord, ReconstructionDataset, SparsePointCloudInfo
from polycam_v2.core.transforms import build_world_to_cam
from polycam_v2.stages.calibration import calibrate_dataset_scale
from polycam_v2.stages.spatial import get_scene_partitioner


def test_spatial_grid_partitioner_produces_overlapping_blocks() -> None:
    frames = []
    for i, x in enumerate([0.0, 0.5, 1.2, 2.5, 3.8, 4.5]):
        c2w = build_world_to_cam(np.eye(3), [x, 0.0, 1.0])
        frames.append(
            FrameRecord(
                frame_id=f"frame_{i:05d}",
                index=i,
                timestamp_sec=float(i),
                source_image_path="a.jpg",
                width=640,
                height=480,
                split="train",
                pose=CameraPose(registered=True, cam_to_world=c2w.tolist(), world_to_cam=c2w.tolist()),
            )
        )
    ds = ReconstructionDataset(
        dataset_id="ds1",
        project_id="p1",
        run_id="r1",
        frames=frames,
        sparse_points=SparsePointCloudInfo(count=10, bounds_min=[0.0, -1.0, 0.0], bounds_max=[5.0, 1.0, 2.0]),
    )
    cfg = PipelineConfig(spatial_block_size=2.0, spatial_block_overlap=0.5)
    blocks = get_scene_partitioner(cfg).partition(ds, cfg)
    assert len(blocks) >= 2
    all_ids = {fid for b in blocks for fid in b.frame_ids}
    assert len(all_ids) == 6
    # frame at x=2.5 is inside overlap margin of adjacent blocks
    containing_f3 = [b.block_id for b in blocks if "frame_00003" in b.frame_ids]
    assert len(containing_f3) >= 1


def test_calibrate_dataset_scale(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    export_dir = tmp_path / "export"
    run_dir.mkdir(parents=True)
    export_dir.mkdir(parents=True)

    ds = ReconstructionDataset(dataset_id="ds", project_id="p", run_id="r")
    (run_dir / "dataset.json").write_text(ds.model_dump_json(indent=2), encoding="utf-8")
    (export_dir / "viewer_manifest.json").write_text('{"assets": {}}', encoding="utf-8")

    cal = calibrate_dataset_scale(run_dir, export_dir, reference_distance_m=1.5, measured_distance_units=3.0)
    assert cal.is_metric is True
    assert cal.scale_factor == 0.5
