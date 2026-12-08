from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np

from ..core.contracts import CameraIntrinsics
from ..core.transforms import build_world_to_cam, invert_se3, qvec_to_rotmat

CAMERA_MODEL_IDS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


@dataclass
class ColmapImagePose:
    image_id: int
    name: str
    camera_id: int
    qvec: list[float]
    tvec: list[float]
    world_to_cam: np.ndarray
    cam_to_world: np.ndarray
    num_points2d: int
    num_triangulated: int


@dataclass
class ColmapPoint3D:
    point3d_id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    track_length: int


def _read_next_bytes(fid: BinaryIO, num_bytes: int, fmt: str) -> tuple:
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError("Unexpected EOF while reading COLMAP binary file")
    return struct.unpack("<" + fmt, data)


def _camera_from_params(camera_id: int, model: str, width: int, height: int, params: list[float]) -> CameraIntrinsics:
    m = model.upper()
    if m == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
        dist: list[float] = []
    elif m == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        dist = []
    elif m in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = params[0]
        cx, cy = params[1], params[2]
        dist = list(params[3:])
    else:
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
        dist = list(params[4:])

    return CameraIntrinsics(
        camera_id=camera_id,
        model=model,
        width=width,
        height=height,
        fx=float(fx),
        fy=float(fy),
        cx=float(cx),
        cy=float(cy),
        distortion_params=[float(v) for v in dist],
        colmap_params=[float(v) for v in params],
    )


def read_cameras_binary(path: Path) -> dict[int, CameraIntrinsics]:
    cameras: dict[int, CameraIntrinsics] = {}
    with open(path, "rb") as fid:
        (num_cameras,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            cam_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            model_name, num_params = CAMERA_MODEL_IDS[model_id]
            params = list(_read_next_bytes(fid, 8 * num_params, "d" * num_params))
            cameras[int(cam_id)] = _camera_from_params(int(cam_id), model_name, int(width), int(height), params)
    return cameras


def read_cameras_text(path: Path) -> dict[int, CameraIntrinsics]:
    cameras: dict[int, CameraIntrinsics] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id = int(parts[0])
        model_name = parts[1]
        width, height = int(parts[2]), int(parts[3])
        params = [float(p) for p in parts[4:]]
        cameras[cam_id] = _camera_from_params(cam_id, model_name, width, height, params)
    return cameras


def read_images_binary(path: Path) -> dict[str, ColmapImagePose]:
    images: dict[str, ColmapImagePose] = {}
    with open(path, "rb") as fid:
        (num_images,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = [float(v) for v in props[1:5]]
            tvec = [float(v) for v in props[5:8]]
            camera_id = int(props[8])
            name_chars: list[bytes] = []
            while True:
                ch = fid.read(1)
                if ch in (b"\x00", b""):
                    break
                name_chars.append(ch)
            image_name = b"".join(name_chars).decode("utf-8")
            (num_points2d,) = _read_next_bytes(fid, 8, "Q")
            triangulated = 0
            if num_points2d > 0:
                raw = fid.read(24 * num_points2d)
                for idx in range(num_points2d):
                    pid = struct.unpack_from("<q", raw, idx * 24 + 16)[0]
                    if pid != -1:
                        triangulated += 1
            R = qvec_to_rotmat(qvec)
            w2c = build_world_to_cam(R, tvec)
            c2w = invert_se3(w2c)
            images[image_name] = ColmapImagePose(
                image_id=image_id,
                name=image_name,
                camera_id=camera_id,
                qvec=qvec,
                tvec=tvec,
                world_to_cam=w2c,
                cam_to_world=c2w,
                num_points2d=int(num_points2d),
                num_triangulated=triangulated,
            )
    return images


def read_images_text(path: Path) -> dict[str, ColmapImagePose]:
    images: dict[str, ColmapImagePose] = {}
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for i in range(0, len(lines), 2):
        elems = lines[i].split()
        image_id = int(elems[0])
        qvec = [float(v) for v in elems[1:5]]
        tvec = [float(v) for v in elems[5:8]]
        camera_id = int(elems[8])
        image_name = " ".join(elems[9:])
        pts_line = lines[i + 1].split() if i + 1 < len(lines) else []
        num_pts = len(pts_line) // 3
        tri = sum(1 for j in range(num_pts) if int(pts_line[3 * j + 2]) != -1)
        R = qvec_to_rotmat(qvec)
        w2c = build_world_to_cam(R, tvec)
        c2w = invert_se3(w2c)
        images[image_name] = ColmapImagePose(
            image_id=image_id,
            name=image_name,
            camera_id=camera_id,
            qvec=qvec,
            tvec=tvec,
            world_to_cam=w2c,
            cam_to_world=c2w,
            num_points2d=num_pts,
            num_triangulated=tri,
        )
    return images


def read_points3d_binary(path: Path) -> list[ColmapPoint3D]:
    points: list[ColmapPoint3D] = []
    with open(path, "rb") as fid:
        (num_points,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            pid = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            err = float(props[7])
            (track_len,) = _read_next_bytes(fid, 8, "Q")
            if track_len > 0:
                fid.seek(8 * track_len, 1)
            points.append(ColmapPoint3D(point3d_id=pid, xyz=xyz, rgb=rgb, error=err, track_length=int(track_len)))
    return points


def read_points3d_text(path: Path) -> list[ColmapPoint3D]:
    points: list[ColmapPoint3D] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        elems = line.split()
        pid = int(elems[0])
        xyz = np.array([float(elems[1]), float(elems[2]), float(elems[3])], dtype=np.float64)
        rgb = np.array([int(elems[4]), int(elems[5]), int(elems[6])], dtype=np.uint8)
        err = float(elems[7])
        track_len = (len(elems) - 8) // 2
        points.append(ColmapPoint3D(point3d_id=pid, xyz=xyz, rgb=rgb, error=err, track_length=track_len))
    return points


def load_colmap_model(model_dir: Path) -> tuple[dict[int, CameraIntrinsics], dict[str, ColmapImagePose], list[ColmapPoint3D]]:
    if (model_dir / "cameras.bin").exists():
        cams = read_cameras_binary(model_dir / "cameras.bin")
        imgs = read_images_binary(model_dir / "images.bin")
        pts = read_points3d_binary(model_dir / "points3D.bin")
        return cams, imgs, pts
    if (model_dir / "cameras.txt").exists():
        cams = read_cameras_text(model_dir / "cameras.txt")
        imgs = read_images_text(model_dir / "images.txt")
        pts = read_points3d_text(model_dir / "points3D.txt")
        return cams, imgs, pts
    raise FileNotFoundError(f"No COLMAP cameras.bin or cameras.txt found in {model_dir}")


def write_ply_xyzrgb(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write standard binary little-endian vertex PLY with x,y,z,red,green,blue."""
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb), 0, 255).astype(np.uint8)
    n = xyz.shape[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(n, dtype=dtype)
    if n > 0:
        arr["x"] = xyz[:, 0]
        arr["y"] = xyz[:, 1]
        arr["z"] = xyz[:, 2]
        arr["red"] = rgb[:, 0]
        arr["green"] = rgb[:, 1]
        arr["blue"] = rgb[:, 2]

    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        arr.tofile(f)
    tmp.replace(path)


_PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def read_ply_vertices(path: Path) -> np.ndarray:
    """Read the vertex element of a binary_little_endian or ASCII PLY into a structured NumPy array."""
    with open(path, "rb") as f:
        fmt = None
        vertex_count = 0
        in_vertex = False
        fields: list[tuple[str, str]] = []
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Invalid PLY file (missing end_header): {path}")
            line = raw_line.decode("ascii", errors="replace").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                if parts[1] == "list":
                    raise ValueError(f"List properties unsupported in vertex element of {path}")
                dt = _PLY_TYPE_MAP.get(parts[1])
                if dt is None:
                    raise ValueError(f"Unsupported PLY property type '{parts[1]}' in {path}")
                fields.append((parts[2], dt))

        dtype = np.dtype(fields)
        if fmt == "binary_little_endian":
            return np.fromfile(f, dtype=dtype, count=vertex_count)
        if fmt == "ascii":
            rows = []
            for _ in range(vertex_count):
                row_txt = f.readline().decode("ascii").strip().split()
                if not row_txt:
                    continue
                rows.append(tuple(np.dtype(dt).type(val) for (_, dt), val in zip(fields, row_txt)))
            return np.array(rows, dtype=dtype)
        raise ValueError(f"Unsupported PLY format '{fmt}' in {path}")

