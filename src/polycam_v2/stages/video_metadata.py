from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from ..config.settings import ToolPaths
from ..core.contracts import StageName, StageResult, VideoMetadata
from ..core.logging_utils import RunLogger


def _parse_fraction(val: str | None) -> float:
    if not val or val == "0/0":
        return 0.0
    if "/" in val:
        num, den = val.split("/", 1)
        d = float(den)
        return float(num) / d if d != 0 else 0.0
    return float(val)


def _extract_rotation_deg(stream: dict) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(round(float(tags["rotate"]))) % 360
        except (TypeError, ValueError):
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"]))) % 360
            except (TypeError, ValueError):
                pass
    return 0


def inspect_video_metadata(
    video_path: Path,
    sha256: str,
    file_size_bytes: int,
    tools: ToolPaths,
    output_json: Path | None = None,
    logger: RunLogger | None = None,
) -> tuple[VideoMetadata, StageResult]:
    """Probe MP4/MOV video stream metadata using ffprobe."""
    t0 = time.perf_counter()
    if not tools.ffprobe_bin:
        raise RuntimeError("ffprobe executable not found. Run scripts/setup_tools.py or configure POLYCAM_FFPROBE_BIN.")

    cmd = [
        tools.ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {proc.stderr.strip()}")

    raw = json.loads(proc.stdout)
    video_streams = [s for s in raw.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError(f"No video stream found in {video_path}")
    vs = video_streams[0]
    fmt = raw.get("format", {})

    width = int(vs.get("width", 0))
    height = int(vs.get("height", 0))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video dimensions {width}x{height} in {video_path}")

    rotation_deg = _extract_rotation_deg(vs)
    if abs(rotation_deg) in (90, 270):
        display_w, display_h = height, width
    else:
        display_w, display_h = width, height

    fps = _parse_fraction(vs.get("r_frame_rate"))
    avg_fps = _parse_fraction(vs.get("avg_frame_rate")) or fps
    duration_sec = float(fmt.get("duration") or vs.get("duration") or 0.0)
    nb_frames_raw = vs.get("nb_frames")
    est_frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else int(round(duration_sec * (avg_fps or fps)))

    tags = {}
    tags.update(fmt.get("tags") or {})
    tags.update(vs.get("tags") or {})

    meta = VideoMetadata(
        filename=video_path.name,
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        container_format=str(fmt.get("format_name", "")),
        codec_name=str(vs.get("codec_name", "")),
        width=width,
        height=height,
        display_width=display_w,
        display_height=display_h,
        rotation_deg=rotation_deg,
        fps=fps,
        avg_fps=avg_fps,
        duration_sec=duration_sec,
        estimated_frame_count=est_frames,
        pix_fmt=str(vs.get("pix_fmt", "")),
        bit_rate=int(fmt["bit_rate"]) if fmt.get("bit_rate") else None,
        camera_make=tags.get("com.apple.quicktime.make") or tags.get("make"),
        camera_model=tags.get("com.apple.quicktime.model") or tags.get("model"),
        tags={str(k): str(v) for k, v in tags.items()},
    )

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Metadata: {meta.display_width}x{meta.display_height} @ {meta.avg_fps:.2f} fps, {meta.duration_sec:.2f}s ({meta.codec_name}, rot={meta.rotation_deg}°)",
            stage=StageName.VIDEO_METADATA.value,
        )
    return meta, StageResult(
        stage=StageName.VIDEO_METADATA,
        status="completed",
        duration_sec=dur,
        outputs=meta.model_dump(),
    )
