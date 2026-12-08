from __future__ import annotations

import json
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import JobStatus, StageName, utc_now_iso
from ..stages.pipeline import run_reconstruction_pipeline
from .store import ProjectJobStore


class ReconstructionWorker:
    """Lightweight single-GPU local worker queue with live event buffering, cancel, and resume."""

    def __init__(self, store: ProjectJobStore, settings: AppSettings) -> None:
        self.store = store
        self.settings = settings
        # Single worker enforces 1 GPU reconstruction at a time on 6 GB VRAM
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="polycam-gpu-worker")
        self._cancel_flags: dict[str, threading.Event] = {}
        self._events: dict[str, deque[dict[str, Any]]] = defaultdict(lambda: deque(maxlen=1500))
        self._subscribers: dict[str, list[threading.Condition]] = defaultdict(list)
        self._lock = threading.Lock()

    def submit_run(
        self,
        project_id: str,
        config: PipelineConfig,
        start_stage: StageName | str = StageName.VIDEO_INGEST,
        resume_checkpoint: Path | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        project = self.store.get_project(project_id)
        if not project:
            raise KeyError(f"Project not found: {project_id}")
        if not project.get("video_path"):
            raise ValueError(f"Project {project_id} has no uploaded video yet.")

        run = (
            self.store.update_run(run_id, status=JobStatus.QUEUED, error_message="")
            if run_id and self.store.get_run(run_id)
            else self.store.create_run(project_id, config.model_dump(), run_id=run_id)
        )
        rid = run["run_id"]
        cancel_evt = threading.Event()
        with self._lock:
            self._cancel_flags[rid] = cancel_evt

        self._executor.submit(
            self._execute_run,
            project_id,
            rid,
            Path(project["video_path"]),
            config,
            start_stage,
            resume_checkpoint,
            cancel_evt,
        )
        return run

    def request_cancel(self, run_id: str) -> bool:
        with self._lock:
            evt = self._cancel_flags.get(run_id)
        if evt is not None:
            evt.set()
            return True
        run = self.store.get_run(run_id)
        if run and run["status"] == JobStatus.QUEUED.value:
            self.store.update_run(run_id, status=JobStatus.CANCELLED, finished_at=utc_now_iso())
            return True
        return False

    def get_events(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            buffered = list(self._events.get(run_id, []))
        if buffered:
            return buffered
        # Fall back to persisted events.jsonl on disk after server restarts
        run = self.store.get_run(run_id)
        if not run:
            return []
        events_file = self.settings.storage.datasets_dir / run["project_id"] / run_id / "events.jsonl"
        if not events_file.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in events_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out

    def _publish_event(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            self._events[run_id].append(event)
            for cond in self._subscribers.get(run_id, []):
                with cond:
                    cond.notify_all()

    def subscribe(self, run_id: str) -> threading.Condition:
        cond = threading.Condition()
        with self._lock:
            self._subscribers[run_id].append(cond)
        return cond

    def unsubscribe(self, run_id: str, cond: threading.Condition) -> None:
        with self._lock:
            subs = self._subscribers.get(run_id, [])
            if cond in subs:
                subs.remove(cond)

    def _execute_run(
        self,
        project_id: str,
        run_id: str,
        video_path: Path,
        config: PipelineConfig,
        start_stage: StageName | str,
        resume_checkpoint: Path | None,
        cancel_evt: threading.Event,
    ) -> None:
        if cancel_evt.is_set():
            self.store.update_run(run_id, status=JobStatus.CANCELLED, finished_at=utc_now_iso())
            return

        self.store.update_run(
            run_id,
            status=JobStatus.RUNNING,
            current_stage=StageName(start_stage).value,
            started_at=utc_now_iso(),
            error_message="",
        )

        def _on_event(ev: dict[str, Any]) -> None:
            self._publish_event(run_id, ev)
            stage = ev.get("stage")
            data = ev.get("data") or ev
            patch: dict[str, Any] = {}
            stage_updates: dict[str, Any] = {}

            if stage and isinstance(data, dict):
                if data.get("stage_status"):
                    stage_updates[stage] = data["stage_status"]
                if "extracted_count" in data:
                    patch["extracted_frames"] = data["extracted_count"]
                if "selected" in data:
                    patch["selected_frames"] = data["selected"]
                if "registered_frames" in data:
                    patch["registered_frames"] = data["registered_frames"]
                if "step" in data and "iterations" in data:
                    patch["train_step"] = data["step"]
                    patch["train_iterations"] = data["iterations"]
                    patch["loss"] = data.get("loss")
                    patch["train_psnr"] = data.get("train_psnr")
                    patch["num_gaussians"] = data.get("num_gaussians")
                    patch["vram_mb"] = data.get("vram_mb")
                    patch["peak_vram_mb"] = data.get("peak_vram_mb")
                    patch["iter_per_sec"] = data.get("iter_per_sec")
                    patch["res_scale"] = data.get("res_scale")
                if data.get("event") == "checkpoint":
                    patch["last_checkpoint_step"] = data.get("step")
                    patch["last_checkpoint_path"] = data.get("path")
                if "duration_sec" in data and stage:
                    patch[f"stage_duration_{stage}"] = data["duration_sec"]

            if stage or patch or stage_updates:
                self.store.update_run(
                    run_id,
                    current_stage=stage if stage and stage != "pipeline" else None,
                    stage_states=stage_updates or None,
                    progress_patch=patch or None,
                )

        try:
            manifest = run_reconstruction_pipeline(
                video_path=video_path,
                project_id=project_id,
                run_id=run_id,
                config=config,
                settings=self.settings,
                start_stage=start_stage,
                resume_checkpoint=resume_checkpoint,
                copy_video=False,
                cancel_flag=cancel_evt.is_set,
                event_listener=_on_event,
            )
            self.store.update_run(
                run_id,
                status=JobStatus.COMPLETED,
                current_stage="completed",
                experiment_id=manifest.experiment_id,
                viewer_manifest_path=manifest.artifacts.get("viewer_manifest"),
                finished_at=utc_now_iso(),
            )
        except InterruptedError as exc:
            self.store.update_run(
                run_id,
                status=JobStatus.CANCELLED,
                error_message=str(exc),
                finished_at=utc_now_iso(),
            )
            self._publish_event(run_id, {"timestamp": utc_now_iso(), "level": "WARNING", "stage": "pipeline", "message": str(exc)})
        except Exception as exc:
            self.store.update_run(
                run_id,
                status=JobStatus.FAILED,
                error_message=str(exc),
                finished_at=utc_now_iso(),
            )
            self._publish_event(run_id, {"timestamp": utc_now_iso(), "level": "ERROR", "stage": "pipeline", "message": str(exc)})

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
