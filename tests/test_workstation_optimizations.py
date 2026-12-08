from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from polycam_v2.api.app import create_app
from polycam_v2.config.hardware import compute_resource_budget, detect_hardware_profile
from polycam_v2.config.settings import PipelineConfig, get_preset_config, load_presets, resolve_settings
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
from polycam_v2.stages.pose_estimate import validate_pose_estimation


def test_hardware_detection_and_budget() -> None:
    prof = detect_hardware_profile()
    assert prof.physical_cores >= 1
    assert prof.logical_threads >= prof.physical_cores
    assert prof.ram_total_gb > 0.0
    budget = compute_resource_budget(prof)
    assert budget.vram_budget_gb >= 1.0
    assert budget.ram_budget_gb >= 2.0
    assert budget.colmap_threads >= 1
    cfg = PipelineConfig()
    assert cfg.vram_limit_gb == pytest.approx(budget.vram_budget_gb, abs=0.5)


def test_workstation_presets_load_and_validate() -> None:
    presets = load_presets()
    for name in (
        "fast",
        "balanced",
        "quality",
        "mcmc_budget",
        "fast_preview",
        "high_quality",
        "max_fidelity",
        "max_fidelity_10gb",
        "experimental_extreme",
    ):
        assert name in presets
        cfg = get_preset_config(name)
        assert cfg.preset == name
        assert cfg.training_resolution >= 256
        assert cfg.max_gaussians >= 1000


def test_storage_budget_10gb_enforces_lean_mode_and_cleanup(tmp_path: Path) -> None:
    cfg_10 = get_preset_config("max_fidelity_10gb")
    assert cfg_10.storage_budget_gb == 10.0
    assert cfg_10.copy_source_video is False
    assert cfg_10.cleanup_intermediates is True
    assert cfg_10.keep_last_checkpoints == 1
    assert cfg_10.dense_max_views is not None and cfg_10.dense_max_views <= 180
    assert cfg_10.dense_max_image_size <= 960

    cfg_override = PipelineConfig(storage_budget_gb=10.0, dense_max_image_size=1920)
    assert cfg_override.copy_source_video is False
    assert cfg_override.cleanup_intermediates is True
    assert cfg_override.keep_last_checkpoints == 1
    assert cfg_override.dense_max_image_size == 960


def test_pose_validation_detects_missing_recording_section() -> None:
    cfg = PipelineConfig(min_registered_ratio=0.5, max_reprojection_error_px=2.5)
    poses = [build_world_to_cam(np.eye(3), [0.2 * i, 0.0, 0.0]) for i in range(15)]
    # 15 registered followed by 15 unregistered -> 50% contiguous gap
    mask = [True] * 15 + [False] * 15
    rep = validate_pose_estimation(30, poses, [0.5] * 200, 200, 1, cfg, registered_mask=mask)
    assert not rep.valid
    assert any(i.code == "MISSING_RECORDING_SECTION" for i in rep.issues)


def test_api_health_includes_hardware_telemetry(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    app = create_app(settings)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        body = r.json()
        assert "cpu_pct" in body
        assert "ram_total_gb" in body
        assert "budget" in body
        assert body["budget"]["vram_budget_gb"] >= 1.0


def test_gsplat_progressive_and_gpu_cache_on_gpu(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    if not settings.tools.splat_python:
        pytest.skip("splat_python not configured")

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    frames = []
    cam = CameraIntrinsics(camera_id=1, model="PINHOLE", width=256, height=256, fx=240.0, fy=240.0, cx=128.0, cy=128.0)
    for i, x in enumerate([-0.6, -0.2, 0.2, 0.6]):
        arr = np.full((256, 256, 3), 35, dtype=np.uint8)
        cv2.circle(arr, (128 - int(x * 60), 128), 32, (60, 200, 240), -1)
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
                width=256,
                height=256,
                camera_id=1,
                split="train" if i < 3 else "val",
                pose=CameraPose(registered=True, world_to_cam=w2c.tolist(), cam_to_world=c2w.tolist()),
            )
        )

    init_ply = tmp_path / "init.ply"
    rng = np.random.default_rng(1)
    pts = rng.uniform([-0.4, -0.4, -0.2], [0.4, 0.4, 0.2], size=(128, 3)).astype(np.float32)
    cols = np.full((128, 3), 200, dtype=np.uint8)
    write_ply_xyzrgb(init_ply, pts, cols)

    ds = ReconstructionDataset(
        dataset_id="ds_prog",
        project_id="p_prog",
        run_id="r_prog",
        cameras={1: cam},
        working_cameras={1: cam},
        frames=frames,
        sparse_points=SparsePointCloudInfo(count=128, ply_path=str(init_ply)),
    )

    cfg = PipelineConfig(
        training_resolution=256,
        iterations=120,
        checkpoint_every=100,
        max_gaussians=2000,
        sh_degree=1,
        antialiased=True,
        progressive_resolution=True,
        image_cache_mode="gpu_uint8",
        enable_tf32=True,
        cleanup_intermediates=True,
        keep_last_checkpoints=1,
    )
    trainer = GsplatTrainer()
    train_out = tmp_path / "train"
    metrics = trainer.train(ds, init_ply, train_out, cfg, settings)
    assert metrics.iterations_completed == 120
    assert metrics.image_cache_mode == "gpu_uint8"
    assert metrics.iter_per_sec is not None and metrics.iter_per_sec > 0.0
    # cleanup_intermediates removes transient prepared_views and intermediate checkpoints after PLY export
    assert not (train_out / "prepared_views_256").exists()
    assert list((train_out / "checkpoints").glob("ckpt_*.pt")) == []
