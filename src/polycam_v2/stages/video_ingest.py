from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from ..core.contracts import StageName, StageResult
from ..core.logging_utils import RunLogger

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}


def compute_sha256(file_path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ingest_video(
    source_video: Path,
    dest_dir: Path,
    copy_source: bool = True,
    logger: RunLogger | None = None,
) -> tuple[Path, str, int, StageResult]:
    """Validate and ingest an MP4 or MOV video without modifying the original file."""
    import time

    t0 = time.perf_counter()
    src = Path(source_video).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    ext = src.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Polycam V2 accepts: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    size_bytes = src.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Video file is empty: {src}")

    if logger:
        logger.emit(f"Hashing input video {src.name} ({size_bytes / (1024 * 1024):.1f} MB)", stage=StageName.VIDEO_INGEST.value)

    sha256 = compute_sha256(src)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if copy_source:
        safe_name = f"input_{sha256[:12]}{ext}"
        staged = dest_dir / safe_name
        if not staged.exists() or staged.stat().st_size != size_bytes:
            tmp = staged.with_suffix(staged.suffix + ".part")
            shutil.copy2(src, tmp)
            tmp.replace(staged)
    else:
        staged = src

    duration = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Video ingested: {staged.name} (sha256={sha256[:12]}...)",
            stage=StageName.VIDEO_INGEST.value,
            data={"sha256": sha256, "size_bytes": size_bytes},
        )
    result = StageResult(
        stage=StageName.VIDEO_INGEST,
        status="completed",
        duration_sec=duration,
        outputs={"staged_video_path": str(staged), "sha256": sha256, "size_bytes": size_bytes},
    )
    return staged, sha256, size_bytes, result
