from __future__ import annotations

import numpy as np
import pytest

from polycam_v2.core.contracts import CameraIntrinsics
from polycam_v2.core.transforms import (
    build_world_to_cam,
    compute_scene_to_viewer_matrix,
    compute_trajectory_stats,
    invert_se3,
    opencv_cam_to_threejs_pose,
    qvec_to_rotmat,
    rotmat_to_qvec,
    scale_intrinsics,
    transform_points,
    validate_se3,
)


def test_quaternion_roundtrip_and_se3_inverse() -> None:
    q = np.array([0.85, -0.25, 0.35, 0.30], dtype=np.float64)
    q = q / np.linalg.norm(q)
    R = qvec_to_rotmat(q)
    q_back = rotmat_to_qvec(R)
    assert np.allclose(q, q_back, atol=1e-6) or np.allclose(q, -q_back, atol=1e-6)

    t = np.array([1.2, -0.5, 2.3], dtype=np.float64)
    w2c = build_world_to_cam(R, t)
    c2w = invert_se3(w2c)
    assert np.allclose(w2c @ c2w, np.eye(4), atol=1e-6)
    validate_se3(w2c)
    validate_se3(c2w)


def test_scale_intrinsics_preserves_projection() -> None:
    cam = CameraIntrinsics(
        camera_id=1,
        model="OPENCV",
        width=1920,
        height=1080,
        fx=1500.0,
        fy=1500.0,
        cx=960.0,
        cy=540.0,
        distortion_params=[0.1, -0.2, 0.001, -0.002],
    )
    scaled = scale_intrinsics(cam, 960, 540)
    assert scaled.fx == pytest.approx(750.0)
    assert scaled.fy == pytest.approx(750.0)
    assert scaled.cx == pytest.approx(480.0)
    assert scaled.cy == pytest.approx(270.0)
    assert scaled.distortion_params == cam.distortion_params

    with pytest.raises(ValueError):
        scale_intrinsics(cam, 1000, 1000)


def test_scene_to_viewer_aligns_up_and_preserves_rigid_distances() -> None:
    # Two upright cameras in OpenCV Y-down convention (identity orientation -> up is -Y = [0, -1, 0])
    c2w_a = build_world_to_cam(np.eye(3), [0.0, 0.0, 0.0])
    c2w_b = build_world_to_cam(np.eye(3), [2.0, 0.0, 1.0])
    pts = np.array([[0.0, 0.0, 3.0], [1.0, -1.0, 3.0]], dtype=np.float64)

    s2v = compute_scene_to_viewer_matrix([c2w_a, c2w_b], scene_center=np.array([0.5, 0.0, 3.0]))
    validate_se3(s2v)

    three_a = opencv_cam_to_threejs_pose(c2w_a, s2v)
    validate_se3(three_a)
    # In Three.js viewer, camera up (+Y local) should point toward world +Y ([0, 1, 0])
    assert three_a[:3, 1] == pytest.approx([0.0, 1.0, 0.0], abs=1e-5)

    pts_v = transform_points(pts, s2v)
    assert np.linalg.norm(pts_v[0] - pts_v[1]) == pytest.approx(np.linalg.norm(pts[0] - pts[1]), abs=1e-6)


def test_trajectory_stats_detects_jump() -> None:
    mats = [build_world_to_cam(np.eye(3), [0.1 * i, 0.0, 0.0]) for i in range(5)]
    mats.append(build_world_to_cam(np.eye(3), [5.0, 0.0, 0.0]))
    stats = compute_trajectory_stats(mats)
    assert stats["median_step_units"] == pytest.approx(0.1)
    assert stats["max_step_jump_ratio"] > 10.0
