"""Run a reproducible experiment from a JSON config file."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from polycam_v2.config.settings import PipelineConfig, resolve_settings  # noqa: E402
from polycam_v2.stages.pipeline import run_reconstruction_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a Polycam V2 reconstruction experiment from JSON config")
    parser.add_argument("--config", type=Path, required=True, help="JSON config file")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--start-stage", default="video_ingest")
    parser.add_argument("--storage-dir", type=Path, default=None)
    args = parser.parse_args()

    raw = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = PipelineConfig(**raw)
    settings = resolve_settings(args.storage_dir)

    manifest = run_reconstruction_pipeline(
        video_path=args.video,
        project_id=args.project_id,
        run_id=args.run_id,
        config=cfg,
        settings=settings,
        start_stage=args.start_stage,
        event_listener=lambda ev: print(f"[{ev.get('stage', 'exp')}] {ev.get('message', '')}", flush=True)
        if ev.get("message")
        else None,
    )
    print(manifest.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
