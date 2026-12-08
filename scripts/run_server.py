from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from polycam_v2.api.app import create_app  # noqa: E402
from polycam_v2.config.settings import resolve_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Start Polycam V2 FastAPI server and web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--storage-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = resolve_settings(args.storage_dir)
    app = create_app(settings)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
