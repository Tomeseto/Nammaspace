from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..config.hardware import get_cached_resource_budget
from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import CameraIntrinsics, FrameRecord, ReconstructionDataset, StageName, StageResult, TrainingMetrics
from ..core.interfaces import GaussianTrainer, ProgressCallback
from ..core.logging_utils import RunLogger
from ..core.transforms import scale_intrinsics


def _prepare_single_view(
    frame: FrameRecord,
    cameras: dict[int, CameraIntrinsics],
    working_cameras: dict[int, CameraIntrinsics],
    train_images_dir: Path,
    max_edge: int,
    jpeg_quality: int,
) -> tuple[str, dict[str, Any]] | None:
    src_path = Path(frame.source_image_path)
    cam_map = cameras
    if not src_path.is_file() or frame.camera_id not in cam_map:
        src_path = Path(frame.working_image_path or frame.source_image_path)
        cam_map = working_cameras or cameras

    if frame.camera_id is None or frame.camera_id not in cam_map:
        return None
    cam: CameraIntrinsics = cam_map[frame.camera_id]
    img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if cam.width != w or cam.height != h:
        cam = scale_intrinsics(cam, w, h)

    # Undistort into exact pinhole frame when radial/tangential distortion is non-zero
    dist = cam.distortion_params
    if dist and any(abs(float(d)) > 1e-7 for d in dist):
        K_mat = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist_4 = np.zeros(4, dtype=np.float64)
        for idx, val in enumerate(dist[:4]):
            dist_4[idx] = float(val)
        img = cv2.undistort(img, K_mat, dist_4, None, K_mat)

    cur_max = max(w, h)
    if cur_max > max_edge:
        scale = max_edge / float(cur_max)
        tw = max(16, int(round(w * scale)) & ~1)
        th = max(16, int(round(h * scale)) & ~1)
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cam = scale_intrinsics(cam, tw, th)

    out_img = train_images_dir / f"{frame.frame_id}.jpg"
    cv2.imwrite(str(out_img), img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])

    view_entry = {
        "frame_id": frame.frame_id,
        "image_path": str(out_img.resolve()),
        "width": cam.width,
        "height": cam.height,
        "fx": cam.fx,
        "fy": cam.fy,
        "cx": cam.cx,
        "cy": cam.cy,
        "world_to_cam": frame.pose.world_to_cam,
    }
    return frame.split, view_entry


def _prepare_training_views(
    dataset: ReconstructionDataset,
    train_images_dir: Path,
    max_edge: int,
    jpeg_quality: int = 95,
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare undistorted, resolution-capped training & validation views with exact scaled intrinsics in parallel."""
    train_images_dir.mkdir(parents=True, exist_ok=True)
    eligible = [
        frame
        for frame in dataset.frames
        if frame.split != "unselected"
        and frame.pose is not None
        and frame.pose.registered
        and frame.pose.world_to_cam is not None
        and frame.camera_id is not None
    ]
    if not eligible:
        return [], []

    train_views: list[dict[str, Any]] = []
    val_views: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, min(len(eligible), max_workers))) as pool:
        results = list(
            pool.map(
                lambda f: _prepare_single_view(
                    f,
                    dataset.cameras,
                    dataset.working_cameras,
                    train_images_dir,
                    max_edge,
                    jpeg_quality,
                ),
                eligible,
            )
        )

    for res in results:
        if res is None:
            continue
        split, view_entry = res
        if split == "val":
            val_views.append(view_entry)
        else:
            train_views.append(view_entry)

    return train_views, val_views


class GsplatTrainer(GaussianTrainer):
    name = "gsplat"

    def train(
        self,
        dataset: ReconstructionDataset,
        init_ply: Path,
        output_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        resume_checkpoint: Path | None = None,
        cancel_flag: Callable[[], bool] | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> TrainingMetrics:
        splat_py = settings.tools.splat_python
        if not splat_py:
            raise RuntimeError(
                "Isolated gsplat Python environment not found. Run scripts/setup_env.py or set POLYCAM_SPLAT_PYTHON."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir = output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cancel_file = output_dir / ".cancel_requested"
        if cancel_file.exists():
            cancel_file.unlink()

        budget = get_cached_resource_budget()
        io_workers = config.cpu_threads or budget.cpu_workers_io
        worker_script = Path(__file__).resolve().parent / "gsplat_worker.py"
        resolution = config.training_resolution
        max_gaussians = config.max_gaussians
        attempts = 2 if config.oom_auto_retry else 1
        fallbacks: list[str] = []

        last_error = ""
        for attempt in range(attempts):
            train_images_dir = output_dir / f"prepared_views_{resolution}"
            train_views, val_views = _prepare_training_views(
                dataset,
                train_images_dir,
                resolution,
                jpeg_quality=config.jpeg_quality,
                max_workers=io_workers,
            )
            if not train_views:
                raise RuntimeError("No registered training views available for Gaussian Splatting.")

            worker_cfg = {
                "seed": config.seed,
                "init_ply": str(init_ply.resolve()),
                "output_dir": str(output_dir.resolve()),
                "checkpoints_dir": str(ckpt_dir.resolve()),
                "cancel_file": str(cancel_file.resolve()),
                "resume_checkpoint": str(resume_checkpoint.resolve()) if resume_checkpoint else None,
                "iterations": config.iterations,
                "max_gaussians": max_gaussians,
                "strategy": config.strategy,
                "absgrad": config.absgrad,
                "antialiased": config.antialiased,
                "sh_degree": config.sh_degree,
                "checkpoint_every": config.checkpoint_every,
                "keep_last_checkpoints": config.keep_last_checkpoints,
                "cleanup_intermediates": config.cleanup_intermediates,
                "vram_limit_gb": config.vram_limit_gb,
                "ram_budget_gb": budget.ram_budget_gb,
                "image_cache_mode": config.image_cache_mode,
                "enable_tf32": config.enable_tf32,
                "packed": config.packed,
                "progressive_resolution": config.progressive_resolution,
                "progressive_schedule": config.progressive_schedule,
                "io_workers": io_workers,
                "train_views": train_views,
                "val_views": val_views,
            }
            cfg_path = output_dir / "worker_config.json"
            cfg_path.write_text(json.dumps(worker_cfg, indent=2), encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [splat_py, "-B", "-u", str(worker_script), "--config", str(cfg_path)]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )

            oom_hit = False
            tail_lines: list[str] = []
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if cancel_flag and cancel_flag() and not cancel_file.exists():
                    cancel_file.write_text("cancel", encoding="utf-8")
                line = raw_line.strip()
                if not line:
                    continue
                tail_lines.append(line)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    if on_progress:
                        on_progress("gaussian_train", {"message": line})
                    continue

                ev_type = ev.get("event")
                if ev_type == "oom":
                    oom_hit = True
                    last_error = str(ev.get("message", "CUDA out of memory"))
                    if ev.get("checkpoint"):
                        resume_checkpoint = Path(ev["checkpoint"])
                elif ev_type == "warning" and ev.get("fallback"):
                    fallbacks.append(str(ev["fallback"]))
                if on_progress:
                    on_progress("gaussian_train", ev)

            rc = proc.wait()
            if rc == 0:
                if config.cleanup_intermediates and train_images_dir.is_dir():
                    import shutil
                    shutil.rmtree(train_images_dir, ignore_errors=True)
                summary = json.loads((output_dir / "training_summary.json").read_text(encoding="utf-8"))
                merged_fallbacks = list(dict.fromkeys([*fallbacks, *summary.get("fallbacks", [])]))
                return TrainingMetrics(
                    trainer=summary["trainer"],
                    strategy=summary["strategy"],
                    iterations_completed=summary["iterations_completed"],
                    final_loss=summary["final_loss"],
                    final_l1_loss=summary.get("final_l1_loss"),
                    final_ssim_loss=summary.get("final_ssim_loss"),
                    train_psnr_est=summary.get("train_psnr_est"),
                    num_gaussians=summary["num_gaussians"],
                    peak_vram_mb=summary["peak_vram_mb"],
                    duration_sec=summary["duration_sec"],
                    iter_per_sec=summary.get("iter_per_sec"),
                    image_cache_mode=summary.get("image_cache_mode"),
                    resumed_from_checkpoint=summary.get("resumed_from_checkpoint"),
                    checkpoints=summary.get("checkpoints", []),
                    oom_events=summary.get("oom_events", 0) + attempt,
                    fallbacks=merged_fallbacks,
                    raw_ply_path=summary["raw_ply_path"],
                    history=summary.get("history", []),
                )
            if rc == 3:
                raise InterruptedError("Gaussian Splatting training cancelled by user (checkpoint saved).")
            if (rc == 4 or oom_hit) and attempt + 1 < attempts:
                prev_res, prev_gauss = resolution, max_gaussians
                resolution = max(512, int(resolution * 0.75) & ~1)
                max_gaussians = max(200_000, int(max_gaussians * 0.7))
                fb_msg = (
                    f"CUDA OOM fallback: lowered training_resolution from {prev_res}px to {resolution}px "
                    f"and max_gaussians from {prev_gauss:,} to {max_gaussians:,} "
                    "(reduces fine spatial detail and Gaussian capacity)."
                )
                fallbacks.append(fb_msg)
                if on_progress:
                    on_progress(
                        "gaussian_train",
                        {
                            "event": "warning",
                            "fallback": fb_msg,
                            "message": fb_msg,
                        },
                    )
                continue
            err_detail = last_error or "\n".join(tail_lines[-10:])
            raise RuntimeError(f"gsplat worker failed (exit={rc}): {err_detail}")

        raise RuntimeError(f"gsplat training failed after OOM retry: {last_error}")


def run_gaussian_training_stage(
    dataset: ReconstructionDataset,
    init_ply: Path,
    train_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    resume_checkpoint: Path | None = None,
    cancel_flag: Callable[[], bool] | None = None,
    logger: RunLogger | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[TrainingMetrics, StageResult]:
    t0 = time.perf_counter()
    trainer = GsplatTrainer()

    def _bridge(stage: str, payload: dict[str, Any]) -> None:
        if on_progress:
            on_progress(stage, payload)
        if logger:
            ev_type = payload.get("event")
            if ev_type == "progress":
                ips = payload.get("iter_per_sec")
                ips_str = f" {ips:.1f}it/s" if isinstance(ips, (int, float)) else ""
                logger.emit(
                    f"Iter {payload.get('step')}/{payload.get('iterations')}{ips_str} | "
                    f"loss={payload.get('loss')} psnr={payload.get('train_psnr')}dB | "
                    f"splats={payload.get('num_gaussians')} | vram={payload.get('vram_mb')}MB",
                    stage=StageName.GAUSSIAN_TRAIN.value,
                    data=payload,
                )
            elif ev_type in ("warning", "oom", "error", "checkpoint", "started"):
                logger.emit(
                    str(payload.get("message") or f"{ev_type}: {payload}"),
                    level="WARNING" if ev_type in ("warning", "oom") else "ERROR" if ev_type == "error" else "INFO",
                    stage=StageName.GAUSSIAN_TRAIN.value,
                    data=payload,
                )

    metrics = trainer.train(
        dataset=dataset,
        init_ply=init_ply,
        output_dir=train_dir,
        config=config,
        settings=settings,
        resume_checkpoint=resume_checkpoint,
        cancel_flag=cancel_flag,
        on_progress=_bridge,
    )
    dur = time.perf_counter() - t0
    return metrics, StageResult(
        stage=StageName.GAUSSIAN_TRAIN,
        status="completed",
        duration_sec=dur,
        outputs=metrics.model_dump(exclude={"history"}),
        warnings=list(metrics.fallbacks),
    )
