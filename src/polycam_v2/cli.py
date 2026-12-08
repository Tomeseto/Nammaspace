from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config.settings import get_preset_config, resolve_settings
from .experiments.compare import compare_experiments
from .experiments.registry import list_experiments
from .stages.pipeline import STAGE_ORDER, run_reconstruction_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="polycam-v2", description="Polycam V2 3D Reconstruction CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("reconstruct", help="Run end-to-end reconstruction on an MP4/MOV video")
    run_p.add_argument("--video", type=Path, help="Input .mp4 or .mov video file")
    run_p.add_argument("--project-id", required=True, help="Project identifier")
    run_p.add_argument("--run-id", default=None, help="Optional run identifier")
    run_p.add_argument("--preset", default="balanced", help="Preset name from config/presets.json")
    run_p.add_argument("--iterations", type=int, default=None)
    run_p.add_argument("--max-gaussians", type=int, default=None)
    run_p.add_argument("--checkpoint-every", type=int, default=None)
    run_p.add_argument("--resolution", type=int, default=None)
    run_p.add_argument("--working-max-edge", type=int, default=None)
    run_p.add_argument("--target-fps", type=float, default=None)
    run_p.add_argument("--max-frames", type=int, default=None)
    run_p.add_argument("--max-candidate-frames", type=int, default=None)
    run_p.add_argument("--decode-mode", choices=["auto", "nvdec", "cpu"], default=None)
    run_p.add_argument("--cpu-threads", type=int, default=None)
    run_p.add_argument("--strategy", choices=["default", "mcmc"], default=None)
    run_p.add_argument("--absgrad", action="store_true", default=None)
    run_p.add_argument("--antialiased", action="store_true", default=None)
    run_p.add_argument("--progressive-resolution", action="store_true", default=None)
    run_p.add_argument("--image-cache-mode", choices=["auto", "gpu_uint8", "cpu_pinned", "disk"], default=None)
    run_p.add_argument("--no-tf32", action="store_true")
    run_p.add_argument("--no-packed", action="store_true")
    run_p.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], default=None)
    run_p.add_argument("--frame-selector", choices=["uniform", "quality_aware"], default=None)
    run_p.add_argument("--feature-type", choices=["SIFT", "ALIKED"], default=None)
    run_p.add_argument("--matcher-type", default=None)
    run_p.add_argument("--mapper-type", choices=["incremental", "global"], default=None)
    run_p.add_argument("--colmap-max-num-features", type=int, default=None)
    run_p.add_argument("--colmap-guided-matching", action="store_true", default=None)
    run_p.add_argument("--loop-closure-overlap", type=int, default=None)
    run_p.add_argument("--no-sfm-cache", action="store_true")
    run_p.add_argument("--enable-dense", action="store_true", default=None)
    run_p.add_argument("--dense-max-image-size", type=int, default=None)
    run_p.add_argument("--dense-max-views", type=int, default=None)
    run_p.add_argument("--geometry-initializer", choices=["sparse_colmap", "dense_fused"], default=None)
    run_p.add_argument("--poisson-depth", type=int, default=None)
    run_p.add_argument("--no-copy-video", action="store_true")
    run_p.add_argument("--max-storage-gb", type=float, default=None)
    run_p.add_argument("--cleanup-intermediates", action="store_true", default=None)
    run_p.add_argument("--keep-checkpoints", type=int, default=None)
    run_p.add_argument("--start-stage", default="video_ingest", choices=[s.value for s in STAGE_ORDER])
    run_p.add_argument("--source-run-id", default=None, help="Clone dataset/SfM from an existing run into a new run-id")
    run_p.add_argument("--resume-checkpoint", type=Path, default=None)
    run_p.add_argument("--storage-dir", type=Path, default=None)
    run_p.add_argument("--no-mesh", action="store_true")

    exp_p = sub.add_parser("experiments", help="List recorded experiments")
    exp_p.add_argument("--storage-dir", type=Path, default=None)

    cmp_p = sub.add_parser("compare", help="Compare two or more experiment manifests")
    cmp_p.add_argument("experiments", nargs="+", help="Experiment IDs or JSON paths")
    cmp_p.add_argument("--storage-dir", type=Path, default=None)

    args = parser.parse_args(argv)
    settings = resolve_settings(args.storage_dir)

    if args.command == "reconstruct":
        overrides = {
            "iterations": args.iterations,
            "max_gaussians": args.max_gaussians,
            "checkpoint_every": args.checkpoint_every,
            "training_resolution": args.resolution,
            "working_max_edge": args.working_max_edge,
            "target_fps": args.target_fps,
            "max_frames": args.max_frames,
            "max_candidate_frames": args.max_candidate_frames,
            "decode_mode": args.decode_mode,
            "cpu_threads": args.cpu_threads,
            "strategy": args.strategy,
            "absgrad": args.absgrad,
            "antialiased": args.antialiased,
            "progressive_resolution": args.progressive_resolution,
            "image_cache_mode": args.image_cache_mode,
            "enable_tf32": False if args.no_tf32 else None,
            "packed": False if args.no_packed else None,
            "sh_degree": args.sh_degree,
            "frame_selector": args.frame_selector,
            "colmap_feature_type": args.feature_type,
            "colmap_matcher_type": args.matcher_type,
            "colmap_mapper_type": args.mapper_type,
            "colmap_max_num_features": args.colmap_max_num_features,
            "colmap_guided_matching": args.colmap_guided_matching,
            "loop_closure_overlap": args.loop_closure_overlap,
            "reuse_sfm_cache": False if args.no_sfm_cache else None,
            "enable_dense": args.enable_dense,
            "depth_backend": "colmap_mvs" if args.enable_dense else None,
            "dense_max_image_size": args.dense_max_image_size,
            "dense_max_views": args.dense_max_views,
            "geometry_initializer": args.geometry_initializer,
            "poisson_depth": args.poisson_depth,
            "copy_source_video": False if args.no_copy_video else None,
            "storage_budget_gb": args.max_storage_gb,
            "cleanup_intermediates": args.cleanup_intermediates,
            "keep_last_checkpoints": args.keep_checkpoints,
            "enable_mesh": False if args.no_mesh else None,
        }
        cfg = get_preset_config(args.preset, **overrides)
        manifest = run_reconstruction_pipeline(
            video_path=args.video,
            project_id=args.project_id,
            run_id=args.run_id,
            config=cfg,
            settings=settings,
            start_stage=args.start_stage,
            source_run_id=args.source_run_id,
            resume_checkpoint=args.resume_checkpoint,
            event_listener=lambda ev: print(f"[{ev.get('stage', 'pipeline')}] {ev.get('message', '')}", flush=True)
            if ev.get("message")
            else None,
        )
        print(manifest.model_dump_json(indent=2))
        return 0

    if args.command == "experiments":
        print(json.dumps(list_experiments(settings.storage.experiments_dir), indent=2))
        return 0

    if args.command == "compare":
        print(json.dumps(compare_experiments(args.experiments, settings.storage.experiments_dir), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
