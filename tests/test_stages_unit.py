from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from polycam_v2.config.settings import PipelineConfig
from polycam_v2.core.contracts import FrameRecord
from polycam_v2.stages.colmap_io import read_ply_vertices, write_ply_xyzrgb
from polycam_v2.stages.frame_quality import analyze_frame_quality
from polycam_v2.stages.keyframe_select import get_frame_selector
from polycam_v2.stages.pose_estimate import validate_pose_estimation


def _make_textured_frame(path: Path, shift_px: int = 0, blur_ksize: int = 0) -> None:
    rng = np.random.default_rng(123)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(40):
        x = int(rng.integers(20, 280)) + shift_px
        y = int(rng.integers(20, 200))
        color = tuple(int(c) for c in rng.integers(50, 255, size=3))
        cv2.rectangle(img, (x, y), (x + 25, y + 25), color, -1)
    cv2.putText(img, f"F{shift_px}", (20 + shift_px, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 12.0)
    cv2.imwrite(str(path), img)


def test_quality_analysis_and_keyframe_selection(tmp_path: Path) -> None:
    frames: list[FrameRecord] = []
    for i in range(12):
        p = tmp_path / f"frame_{i:05d}.jpg"
        blur = 21 if i == 4 else 0
        _make_textured_frame(p, shift_px=i * 3, blur_ksize=blur)
        frames.append(
            FrameRecord(
                frame_id=f"frame_{i:05d}",
                index=i,
                timestamp_sec=i * 0.5,
                source_image_path=str(p),
                working_image_path=str(p),
                width=320,
                height=240,
                working_width=320,
                working_height=240,
            )
        )

    cfg = PipelineConfig(min_sharpness=40.0, max_frames=10, heldout_stride=4)
    analyzed, _ = analyze_frame_quality(frames, cfg)
    assert analyzed[4].quality is not None
    assert not analyzed[4].quality.accepted
    assert "blurry" in (analyzed[4].quality.rejection_reason or "")

    selector = get_frame_selector("quality_aware")
    selected = selector.select(analyzed, cfg)
    assert len(selected) >= 8
    assert any(f.split == "val" for f in selected)
    assert selected[0].split == "train"
    assert selected[-1].split == "train"


def test_pose_validation_rejects_pure_rotation_and_too_few_frames() -> None:
    cfg = PipelineConfig(min_registered_ratio=0.5, max_reprojection_error_px=2.0)
    # Zero translation across 6 poses -> must reject for insufficient parallax
    stationary = [np.eye(4) for _ in range(6)]
    rep = validate_pose_estimation(6, stationary, [0.5] * 100, 100, 1, cfg)
    assert not rep.valid
    assert any(i.code == "INSUFFICIENT_PARALLAX" for i in rep.issues)

    # Too few registered frames
    few = [np.eye(4), np.eye(4)]
    rep2 = validate_pose_estimation(10, few, [0.5] * 100, 100, 1, cfg)
    assert not rep2.valid
    assert any(i.code == "TOO_FEW_REGISTERED" for i in rep2.issues)


def test_write_ply_xyzrgb(tmp_path: Path) -> None:
    out = tmp_path / "pts.ply"
    xyz = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 128]], dtype=np.uint8)
    write_ply_xyzrgb(out, xyz, rgb)
    v = read_ply_vertices(out)
    assert len(v) == 2
    assert v["red"][0] == 255
