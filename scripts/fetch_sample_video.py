"""Download the public ARKitScenes 41069048.mov sample validation video into local storage.

Source: https://github.com/apple/ARKitScenes (Apple ARKitScenes non-commercial research/validation license).
Never committed to Git; stored under POLYCAM_STORAGE_DIR/sample_videos/.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from polycam_v2.config.settings import resolve_settings  # noqa: E402

SAMPLE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation/41069048/41069048.mov"
EXPECTED_BYTES = 294298122


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch public ARKitScenes 41069048.mov test video")
    parser.add_argument("--storage-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = resolve_settings(args.storage_dir)
    out_dir = settings.storage.root_dir / "sample_videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "arkit_41069048.mov"

    if dst.is_file() and dst.stat().st_size == EXPECTED_BYTES:
        print(f"Already downloaded: {dst}")
        return 0

    tmp = dst.with_suffix(".mov.part")
    print(f"Downloading {SAMPLE_URL} ({EXPECTED_BYTES / (1024 * 1024):.1f} MB) -> {dst} ...")
    with urllib.request.urlopen(SAMPLE_URL, timeout=180) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = tmp.stat().st_size
    if got != EXPECTED_BYTES:
        raise RuntimeError(f"Download size mismatch: got {got} bytes, expected {EXPECTED_BYTES}")
    tmp.replace(dst)
    print(f"Saved {dst} ({got} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
