from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from polycam_v2.config.settings import PipelineConfig, resolve_settings
from polycam_v2.core.contracts import (
    CameraIntrinsics,
    CameraPose,
    FrameRecord,
    ReconstructionDataset,
    SparsePointCloudInfo,
)
from polycam_v2.core.transforms import build_world_to_cam, invert_se3
from polycam_v2.stages.colmap_io import write_ply_xyzrgb
from polycam_v2.stages.gaussian_train import GsplatTrainer


def test_gsplat_checkpoint_and_resume_on_gpu(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    if not settings.tools.splat_python:
        pytest.skip("splat_python not configured")

    # Create tiny synthetic 4-camera scene to verify real CUDA forward/backward, checkpointing, and resume
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    frames = []
    cam = CameraIntrinsics(camera_id=1, model="PINHOLE", width=128, height=128, fx=120.0, fy=120.0, cx=64.0, cy=64.0)
    for i, x in enumerate([-0.6, -0.2, 0.2, 0.6]):
        arr = np.full((128, 128, 3), 40, dtype=np.uint8)
        cv2.circle(arr, (64 - int(x * 30), 64), 18, (40, 180, 230), -1)
        p = img_dir / f"frame_{i:05d}.jpg"
        cv2.imwrite(str(p), arr)
        w2c = build_world_to_cam(np.eye(3), [-x, 0.0, 2.5])
        c2w = invert_se3(w2c)
        frames.append(
            FrameRecord(
                frame_id=f"frame_{i:05d}",
                index=i,
                timestamp_sec=float(i),
                source_image_path=str(p),
                working_image_path=str(p),
                width=128,
                height=128,
                camera_id=1,
                split="train" if i < 3 else "val",
                pose=CameraPose(registered=True, world_to_cam=w2c.tolist(), cam_to_world=c2w.tolist()),
            )
        )

    init_ply = tmp_path / "init.ply"
    rng = np.random.default_rng(0)
    pts = rng.uniform([-0.4, -0.4, -0.2], [0.4, 0.4, 0.2], size=(64, 3)).astype(np.float32)
    cols = np.full((64, 3), 200, dtype=np.uint8)
    write_ply_xyzrgb(init_ply, pts, cols)

    ds = ReconstructionDataset(
        dataset_id="ds_ckpt",
        project_id="p_ckpt",
        run_id="r_ckpt",
        cameras={1: cam},
        working_cameras={1: cam},
        frames=frames,
        sparse_points=SparsePointCloudInfo(count=64, ply_path=str(init_ply)),
    )

    cfg = PipelineConfig(
        training_resolution=256,
        iterations=120,
        checkpoint_every=100,
        max_gaussians=1000,
        sh_degree=0,
        antialiased=False,
    )
    out_dir = tmp_path / "train"
    trainer = GsplatTrainer()
    m1 = trainer.train(ds, init_ply, out_dir, cfg, settings)
    assert m1.iterations_completed == 120
    ckpt_100 = out_dir / "checkpoints" / "ckpt_step_000100.pt"
    assert ckpt_100.is_file()

    # Resume from step 100 up to 200 iterations
    cfg2 = cfg.model_copy(update={"iterations": 200})
    m2 = trainer.train(ds, init_ply, out_dir, cfg2, settings, resume_checkpoint=ckpt_100)
    assert m2.iterations_completed == 200
    assert m2.resumed_from_checkpoint == str(ckpt_100)
    assert Path(m2.raw_ply_path).is_file()
