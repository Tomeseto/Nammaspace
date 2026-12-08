from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import cv2

from ..config.settings import PipelineConfig, ToolPaths
from ..core.contracts import FrameRecord, StageName, StageResult, VideoMetadata
from ..core.logging_utils import RunLogger

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def extract_frames(
    video_path: Path,
    metadata: VideoMetadata,
    frames_root: Path,
    config: PipelineConfig,
    tools: ToolPaths,
    logger: RunLogger | None = None,
) -> tuple[list[FrameRecord], StageResult]:
    """Extract upright high-res frames with timestamps and optional working-scale copies."""
    t0 = time.perf_counter()
    if not tools.ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found. Run scripts/setup_tools.py or configure POLYCAM_FFMPEG_BIN.")

    source_dir = frames_root / "source"
    working_dir = frames_root / "working"
    source_dir.mkdir(parents=True, exist_ok=True)
    working_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous partial frames cleanly inside this run's frames folder
    for existing in list(source_dir.glob("frame_*.jpg")) + list(working_dir.glob("frame_*.jpg")):
        existing.unlink()

    # Cap dense candidate extraction so multi-minute 60fps videos do not explode disk usage
    candidate_fps = config.target_fps
    if metadata.duration_sec > 0:
        max_candidates = max(config.max_frames * 3, 240)
        est_extracted = metadata.duration_sec * candidate_fps
        if est_extracted > max_candidates:
            candidate_fps = max(0.5, max_candidates / metadata.duration_sec)
            if logger:
                logger.emit(
                    f"Capping extraction FPS from {config.target_fps:.2f} to {candidate_fps:.2f} to keep candidate pool <= {max_candidates} frames",
                    level="WARNING",
                    stage=StageName.FRAME_EXTRACT.value,
                )

    out_pattern = str(source_dir / "frame_%05d.jpg")
    vf = f"fps={candidate_fps:.6f},showinfo"
    cmd = [
        tools.ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-q:v",
        "2",
        "-start_number",
        "0",
        out_pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed: {proc.stderr[-1000:]}")

    timestamps: list[float] = []
    for line in proc.stderr.splitlines():
        if "showinfo" in line:
            m = _PTS_TIME_RE.search(line)
            if m:
                timestamps.append(float(m.group(1)))

    extracted_files = sorted(source_dir.glob("frame_*.jpg"))
    if not extracted_files:
        raise RuntimeError("ffmpeg extracted 0 frames from the input video")

    records: list[FrameRecord] = []
    for idx, img_path in enumerate(extracted_files):
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        max_edge = max(w, h)
        work_path = working_dir / img_path.name
        if max_edge > config.working_max_edge:
            scale = config.working_max_edge / float(max_edge)
            ww = max(2, int(round(w * scale)) & ~1)
            wh = max(2, int(round(h * scale)) & ~1)
            resized = cv2.resize(img, (ww, wh), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(work_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        else:
            ww, wh = w, h
            cv2.imwrite(str(work_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        ts = timestamps[idx] if idx < len(timestamps) else (idx / max(candidate_fps, 1e-6))
        records.append(
            FrameRecord(
                frame_id=f"frame_{idx:05d}",
                index=idx,
                timestamp_sec=round(ts, 4),
                source_image_path=str(img_path.resolve()),
                working_image_path=str(work_path.resolve()),
                width=w,
                height=h,
                working_width=ww,
                working_height=wh,
            )
        )

    manifest_path = frames_root / "extracted_frames.json"
    manifest_path.write_text(
        json.dumps([r.model_dump() for r in records], indent=2),
        encoding="utf-8",
    )

    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Extracted {len(records)} frames ({records[0].width}x{records[0].height} source, {records[0].working_width}x{records[0].working_height} working)",
            stage=StageName.FRAME_EXTRACT.value,
            data={"extracted_count": len(records), "effective_fps": candidate_fps},
        )
    return records, StageResult(
        stage=StageName.FRAME_EXTRACT,
        status="completed",
        duration_sec=dur,
        outputs={"extracted_count": len(records), "effective_fps": candidate_fps, "manifest_path": str(manifest_path)},
    )
