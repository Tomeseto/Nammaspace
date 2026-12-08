from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .contracts import CameraIntrinsics


def qvec_to_rotmat(qvec: Iterable[float]) -> np.ndarray:
    """Convert COLMAP quaternion [qw, qx, qy, qz] to a 3x3 rotation matrix."""
    qw, qx, qy, qz = [float(v) for v in qvec]
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm <= 1e-12:
        raise ValueError("Zero-norm quaternion cannot be converted to rotation matrix")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [1.0 - 2.0 * qy * qy - 2.0 * qz * qz, 2.0 * qx * qy - 2.0 * qz * qw, 2.0 * qx * qz + 2.0 * qy * qw],
            [2.0 * qx * qy + 2.0 * qz * qw, 1.0 - 2.0 * qx * qx - 2.0 * qz * qz, 2.0 * qy * qz - 2.0 * qx * qw],
            [2.0 * qx * qz - 2.0 * qy * qw, 2.0 * qy * qz + 2.0 * qx * qw, 1.0 - 2.0 * qx * qx - 2.0 * qy * qy],
        ],
        dtype=np.float64,
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to COLMAP quaternion [qw, qx, qy, qz]."""
    R = np.asarray(R, dtype=np.float64)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 0.5 / math.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def build_world_to_cam(R: np.ndarray, t: Iterable[float]) -> np.ndarray:
    """Assemble 4x4 SE(3) world_to_cam matrix from R (3x3) and t (3,)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(list(t), dtype=np.float64)
    validate_se3(T)
    return T


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Exact inverse of a rigid SE(3) 4x4 matrix."""
    T = np.asarray(T, dtype=np.float64)
    validate_se3(T)
    R = T[:3, :3]
    t = T[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -R.T @ t
    return inv


def validate_se3(T: np.ndarray, atol: float = 1e-3) -> None:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 SE(3) matrix, got {T.shape}")
    if not np.all(np.isfinite(T)):
        raise ValueError("SE(3) matrix contains non-finite values")
    R = T[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(np.linalg.det(R))
    if ortho_err > atol or abs(det - 1.0) > atol:
        raise ValueError(f"Invalid SO(3) rotation block: ortho_err={ortho_err:.2e}, det={det:.4f}")
    if float(np.max(np.abs(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0])))) > 1e-6:
        raise ValueError("Invalid bottom row in SE(3) matrix")


def scale_intrinsics(
    camera: CameraIntrinsics,
    target_width: int,
    target_height: int,
    aspect_tol: float = 0.02,
) -> CameraIntrinsics:
    """Scale camera intrinsics consistently when resizing frames, guarding against aspect distortion."""
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target dimensions must be positive")
    if camera.width <= 0 or camera.height <= 0:
        raise ValueError("Source camera dimensions must be positive")

    src_aspect = camera.width / camera.height
    dst_aspect = target_width / target_height
    if abs(src_aspect - dst_aspect) / max(src_aspect, 1e-6) > aspect_tol:
        raise ValueError(
            f"Incompatible resize aspect ratio: {camera.width}x{camera.height} -> {target_width}x{target_height}"
        )

    sx = target_width / float(camera.width)
    sy = target_height / float(camera.height)
    new_fx = camera.fx * sx
    new_fy = camera.fy * sy
    new_cx = camera.cx * sx
    new_cy = camera.cy * sy

    model = camera.model.upper()
    if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"):
        colmap_params = [new_fx, new_fy, new_cx, new_cy, *camera.distortion_params]
    elif model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        colmap_params = [0.5 * (new_fx + new_fy), new_cx, new_cy, *camera.distortion_params]
    else:
        colmap_params = [new_fx, new_fy, new_cx, new_cy, *camera.distortion_params]

    return CameraIntrinsics(
        camera_id=camera.camera_id,
        model=camera.model,
        width=target_width,
        height=target_height,
        fx=new_fx,
        fy=new_fy,
        cx=new_cx,
        cy=new_cy,
        distortion_params=list(camera.distortion_params),
        colmap_params=colmap_params,
    )


def _rotation_between_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / max(float(np.linalg.norm(v_from)), 1e-12)
    b = v_to / max(float(np.linalg.norm(v_to)), 1e-12)
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.999999:
        return np.eye(3, dtype=np.float64)
    if dot < -0.999999:
        # 180 deg rotation around X axis (matches OpenCV Y-down -> Three.js Y-up)
        return np.diag([1.0, -1.0, -1.0])
    s = float(np.linalg.norm(cross))
    vx = np.array(
        [
            [0.0, -cross[2], cross[1]],
            [cross[2], 0.0, -cross[0]],
            [-cross[1], cross[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def compute_scene_to_viewer_matrix(
    cam_to_world_matrices: list[np.ndarray],
    scene_center: np.ndarray | None = None,
) -> np.ndarray:
    """Compute rigid 4x4 transform mapping OpenCV/COLMAP world coordinates into Three.js Y-up viewer space.

    In OpenCV/COLMAP camera space, +Y points down, so camera local up in world space is -R_c2w[:, 1].
    Averaging camera up vectors estimates scene gravity-up without modifying relative geometry.
    """
    if not cam_to_world_matrices:
        return np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

    up_vectors = np.array([-np.asarray(m, dtype=np.float64)[:3, 1] for m in cam_to_world_matrices])
    mean_up = np.mean(up_vectors, axis=0)
    if float(np.linalg.norm(mean_up)) < 1e-4:
        R_align = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    else:
        R_align = _rotation_between_vectors(mean_up, np.array([0.0, 1.0, 0.0], dtype=np.float64))

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_align
    if scene_center is not None:
        center_rotated = R_align @ np.asarray(scene_center, dtype=np.float64)
        T[:3, 3] = -center_rotated
    validate_se3(T)
    return T


def opencv_cam_to_threejs_pose(
    cam_to_world: np.ndarray,
    scene_to_viewer: np.ndarray,
) -> np.ndarray:
    """Convert an OpenCV cam_to_world matrix into a Three.js Object3D world matrix (+Y up, -Z forward)."""
    c2w_viewer = np.asarray(scene_to_viewer, dtype=np.float64) @ np.asarray(cam_to_world, dtype=np.float64)
    # Local OpenCV camera (+X right, +Y down, +Z forward) -> Three.js camera (+X right, +Y up, -Z forward)
    cam_flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)
    res = c2w_viewer @ cam_flip
    validate_se3(res)
    return res


def transform_points(points_xyz: np.ndarray, matrix_4x4: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size == 0:
        return pts.reshape(0, 3)
    M = np.asarray(matrix_4x4, dtype=np.float64)
    return (pts @ M[:3, :3].T) + M[:3, 3]


def compute_trajectory_stats(cam_to_world_matrices: list[np.ndarray]) -> dict[str, float]:
    if len(cam_to_world_matrices) < 2:
        return {
            "median_step_units": 0.0,
            "max_step_units": 0.0,
            "max_step_jump_ratio": 1.0,
            "trajectory_length_units": 0.0,
        }
    positions = np.array([np.asarray(m, dtype=np.float64)[:3, 3] for m in cam_to_world_matrices])
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    median_step = float(np.median(steps))
    max_step = float(np.max(steps))
    jump_ratio = max_step / max(median_step, 1e-6)
    return {
        "median_step_units": median_step,
        "max_step_units": max_step,
        "max_step_jump_ratio": float(jump_ratio),
        "trajectory_length_units": float(np.sum(steps)),
    }
