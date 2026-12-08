from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from ..config.hardware import get_cached_resource_budget
from ..config.settings import PipelineConfig, ToolPaths
from ..core.contracts import FrameRecord, StageName, StageResult, VideoMetadata
from ..core.logging_utils import RunLogger

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def _process_extracted_frame(
    idx: int,
    img_path: Path,
    working_dir: Path,
    working_max_edge: int,
    jpeg_quality: int,
    ts: float,
) -> FrameRecord | None:
    """Create working-scale frame (parallelized); avoid re-encoding when already within working_max_edge."""
    work_path = working_dir / img_path.name
    # Read header/image dimensions; OpenCV imread is fast and validates readability
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    max_edge = max(w, h)
    if max_edge > working_max_edge:
        scale = working_max_edge / float(max_edge)
        ww = max(2, int(round(w * scale)) & ~1)
        wh = max(2, int(round(h * scale)) & ~1)
        resized = cv2.resize(img, (ww, wh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(work_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    else:
        ww, wh = w, h
        # Preserve native pixels without a second lossy JPEG compression pass
        try:
            os.link(img_path, work_path)
        except OSError:
            shutil.copy2(img_path, work_path)

    return FrameRecord(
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


def extract_frames(
    video_path: Path,
    metadata: VideoMetadata,
    frames_root: Path,
    config: PipelineConfig,
    tools: ToolPaths,
    logger: RunLogger | None = None,
) -> tuple[list[FrameRecord], StageResult]:
    """Extract upright high-res frames with timestamps and parallel working-scale preparation."""
    t0 = time.perf_counter()
    if not tools.ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found. Run scripts/setup_tools.py or configure POLYCAM_FFMPEG_BIN.")

    source_dir = frames_root / "source"
    working_dir = frames_root / "working"
    source_dir.mkdir(parents=True, exist_ok=True)
    working_dir.mkdir(parents=True, exist_ok=True)

    for existing in list(source_dir.glob("frame_*.jpg")) + list(working_dir.glob("frame_*.jpg")):
        existing.unlink()

    warnings: list[str] = []
    candidate_fps = config.target_fps
    if metadata.duration_sec > 0:
        max_candidates = config.max_candidate_frames or max(config.max_frames * 3, 240)
        est_extracted = metadata.duration_sec * candidate_fps
        if est_extracted > max_candidates:
            candidate_fps = max(0.5, max_candidates / metadata.duration_sec)
            msg = (
                f"Capping extraction FPS from {config.target_fps:.2f} to {candidate_fps:.2f} "
                f"to keep candidate pool <= {max_candidates} frames"
            )
            warnings.append(msg)
            if logger:
                logger.emit(msg, level="WARNING", stage=StageName.FRAME_EXTRACT.value)

    budget = get_cached_resource_budget()
    ffmpeg_threads = str(config.cpu_threads or budget.cpu_workers_io)
    out_pattern = str(source_dir / "frame_%05d.jpg")
    vf = f"fps={candidate_fps:.6f},showinfo"

    # Benchmarked on i9-13900K + RTX 4090: multithreaded CPU decode outperforms NVDEC for CPU fps/JPEG filters
    use_nvdec = config.decode_mode == "nvdec"
    active_decode_mode = "nvdec" if use_nvdec else "cpu_mt"

    def _build_cmd(hwaccel_cuda: bool) -> list[str]:
        cmd = [tools.ffmpeg_bin, "-y"]
        if hwaccel_cuda:
            cmd.extend(["-hwaccel", "cuda"])
        else:
            cmd.extend(["-threads", ffmpeg_threads])
        cmd.extend([
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-q:v",
            "2",
            "-start_number",
            "0",
            out_pattern,
        ])
        return cmd

    proc = subprocess.run(_build_cmd(use_nvdec), capture_output=True, text=True, check=False)
    if proc.returncode != 0 and use_nvdec:
        fallback_msg = "NVDEC hardware decode failed; falling back to multithreaded CPU decode."
        warnings.append(fallback_msg)
        if logger:
            logger.emit(fallback_msg, level="WARNING", stage=StageName.FRAME_EXTRACT.value)
        active_decode_mode = "cpu_mt_fallback"
        proc = subprocess.run(_build_cmd(False), capture_output=True, text=True, check=False)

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

    io_workers = min(len(extracted_files), config.cpu_threads or budget.cpu_workers_io)
    ts_list = [
        timestamps[idx] if idx < len(timestamps) else (idx / max(candidate_fps, 1e-6))
        for idx in range(len(extracted_files))
    ]
    with ThreadPoolExecutor(max_workers=max(1, io_workers)) as pool:
        results = list(
            pool.map(
                lambda args: _process_extracted_frame(*args),
                [
                    (idx, p, working_dir, config.working_max_edge, config.jpeg_quality, ts_list[idx])
                    for idx, p in enumerate(extracted_files)
                ],
            )
        )
    records = [r for r in results if r is not None]

    manifest_path = frames_root / "extracted_frames.json"
    manifest_path.write_text(
        json.dumps([r.model_dump() for r in records], indent=2),
        encoding="utf-8",
    )

    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Extracted {len(records)} frames ({records[0].width}x{records[0].height} source, "
            f"{records[0].working_width}x{records[0].working_height} working) via {active_decode_mode} in {dur:.2f}s",
            stage=StageName.FRAME_EXTRACT.value,
            data={"extracted_count": len(records), "effective_fps": candidate_fps, "decode_mode": active_decode_mode},
        )
    return records, StageResult(
        stage=StageName.FRAME_EXTRACT,
        status="completed",
        duration_sec=dur,
        outputs={
            "extracted_count": len(records),
            "effective_fps": candidate_fps,
            "decode_mode": active_decode_mode,
            "manifest_path": str(manifest_path),
        },
        warnings=warnings,
    )
