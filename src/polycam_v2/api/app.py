from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config.settings import AppSettings, PipelineConfig, get_preset_config, load_presets, resolve_settings
from ..core.contracts import JobStatus, StageName
from ..experiments.compare import compare_experiments
from ..experiments.registry import list_experiments, load_experiment_manifest
from ..jobs.store import ProjectJobStore
from ..jobs.worker import ReconstructionWorker
from ..stages.calibration import calibrate_dataset_scale
from ..stages.video_ingest import SUPPORTED_VIDEO_EXTENSIONS
from ..stages.video_metadata import inspect_video_metadata


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


class StartRunRequest(BaseModel):
    preset: str = "balanced"
    overrides: dict[str, Any] = Field(default_factory=dict)


class ResumeRunRequest(BaseModel):
    start_stage: str = "gaussian_train"
    resume_checkpoint: str | None = None


class CompareRequest(BaseModel):
    experiment_ids: list[str] = Field(min_length=2)


class StorageUpdateRequest(BaseModel):
    storage_dir: str = Field(min_length=1)


class ScaleCalibrationRequest(BaseModel):
    reference_distance_m: float = Field(gt=0.0)
    measured_distance_units: float = Field(gt=0.0)


def _query_gpu_telemetry() -> dict[str, Any] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "memory_used_mb": float(parts[1]),
            "memory_total_mb": float(parts[2]),
            "temperature_c": float(parts[3]),
            "utilization_pct": float(parts[4]),
        }
    except Exception:
        return None


def create_app(settings: AppSettings | None = None) -> FastAPI:
    app_settings = settings or resolve_settings()
    store = ProjectJobStore(app_settings.storage.db_path)
    worker = ReconstructionWorker(store, app_settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        worker.shutdown()

    app = FastAPI(title="Polycam V2 API", version="0.1.0", lifespan=lifespan)
    app.state.settings = app_settings
    app.state.store = store
    app.state.worker = worker

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        cur_settings: AppSettings = app.state.settings
        du = shutil.disk_usage(cur_settings.storage.root_dir)
        return {
            "status": "ok",
            "storage_root": str(cur_settings.storage.root_dir),
            "disk_free_gb": round(du.free / (1024 ** 3), 2),
            "disk_total_gb": round(du.total / (1024 ** 3), 2),
            "tools": {
                "ffmpeg": bool(cur_settings.tools.ffmpeg_bin),
                "ffprobe": bool(cur_settings.tools.ffprobe_bin),
                "colmap": bool(cur_settings.tools.colmap_bin),
                "splat_python": bool(cur_settings.tools.splat_python),
                "splat_transform": bool(cur_settings.tools.splat_transform_bin),
                "openmvs": bool(cur_settings.tools.openmvs_dir),
                "vocab_tree": bool(cur_settings.tools.vocab_tree_path),
            },
            "gpu": _query_gpu_telemetry(),
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return {"presets": load_presets()}

    @app.get("/api/capture-guide")
    def get_capture_guide() -> dict[str, str]:
        guide_path = app.state.settings.repo_root / "config" / "capture_guide.md"
        if not guide_path.is_file():
            return {"markdown": ""}
        return {"markdown": guide_path.read_text(encoding="utf-8")}

    @app.get("/api/settings/storage")
    def get_storage_settings() -> dict[str, Any]:
        st = app.state.settings.storage
        return {
            "root_dir": str(st.root_dir),
            "videos_dir": str(st.videos_dir),
            "frames_dir": str(st.frames_dir),
            "datasets_dir": str(st.datasets_dir),
            "checkpoints_dir": str(st.checkpoints_dir),
            "models_dir": str(st.models_dir),
            "temp_dir": str(st.temp_dir),
            "experiments_dir": str(st.experiments_dir),
            "db_path": str(st.db_path),
        }

    @app.post("/api/settings/storage")
    def update_storage_settings(body: StorageUpdateRequest) -> dict[str, Any]:
        new_settings = resolve_settings(Path(body.storage_dir))
        app.state.settings = new_settings
        app.state.store = ProjectJobStore(new_settings.storage.db_path)
        app.state.worker.shutdown()
        app.state.worker = ReconstructionWorker(app.state.store, new_settings)
        return get_storage_settings()

    @app.get("/api/projects")
    def list_projects() -> dict[str, Any]:
        return {"projects": app.state.store.list_projects()}

    @app.post("/api/projects")
    def create_project(body: CreateProjectRequest) -> dict[str, Any]:
        proj = app.state.store.create_project(name=body.name.strip(), description=body.description.strip())
        return {"project": proj}

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str) -> dict[str, Any]:
        proj = app.state.store.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        runs = app.state.store.list_runs_for_project(project_id)
        return {"project": proj, "runs": runs}

    @app.post("/api/projects/{project_id}/upload")
    async def upload_project_video(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        proj = app.state.store.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        orig_name = Path(file.filename or "video.mp4").name
        ext = Path(orig_name).suffix.lower()
        if ext not in SUPPORTED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format '{ext}'. Allowed: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}",
            )

        cur_settings: AppSettings = app.state.settings
        videos_dir = cur_settings.storage.videos_dir / project_id
        videos_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = videos_dir / f"upload_{orig_name}.part"
        hasher = hashlib.sha256()
        total_bytes = 0
        try:
            with open(tmp_path, "wb") as out:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
        finally:
            await file.close()

        if total_bytes == 0:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty")

        sha256 = hasher.hexdigest()
        final_path = videos_dir / f"input_{sha256[:12]}{ext}"
        tmp_path.replace(final_path)

        try:
            meta, _ = inspect_video_metadata(
                final_path,
                sha256=sha256,
                file_size_bytes=total_bytes,
                tools=cur_settings.tools,
            )
            meta_dict = meta.model_dump()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Uploaded video failed ffprobe inspection: {exc}") from exc

        updated = app.state.store.set_project_video(
            project_id=project_id,
            video_filename=orig_name,
            video_path=final_path,
            video_sha256=sha256,
            metadata=meta_dict,
        )
        return {"project": updated}

    @app.post("/api/projects/{project_id}/runs")
    def start_run(project_id: str, body: StartRunRequest) -> dict[str, Any]:
        proj = app.state.store.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj.get("video_path"):
            raise HTTPException(status_code=400, detail="Upload an MP4 or MOV video before starting reconstruction")
        try:
            cfg: PipelineConfig = get_preset_config(body.preset, **body.overrides)
            run = app.state.worker.submit_run(project_id, cfg)
            return {"run": run}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run": run}

    @app.get("/api/runs/{run_id}/logs")
    def get_run_logs(run_id: str, limit: int = Query(default=400, ge=1, le=2000)) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        events = app.state.worker.get_events(run_id)
        return {"events": events[-limit:]}

    @app.get("/api/runs/{run_id}/stream")
    async def stream_run_events(run_id: str) -> StreamingResponse:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")

        async def _event_gen():
            sent = 0
            while True:
                events = app.state.worker.get_events(run_id)
                while sent < len(events):
                    payload = json.dumps(events[sent])
                    sent += 1
                    yield f"data: {payload}\n\n"
                cur = app.state.store.get_run(run_id)
                if cur and cur["status"] in (
                    JobStatus.COMPLETED.value,
                    JobStatus.FAILED.value,
                    JobStatus.CANCELLED.value,
                ):
                    yield f"event: status\ndata: {json.dumps(cur)}\n\n"
                    break
                await asyncio.sleep(0.6)

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        requested = app.state.worker.request_cancel(run_id)
        return {"cancel_requested": requested, "run": app.state.store.get_run(run_id)}

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str, body: ResumeRunRequest) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        if run["status"] == JobStatus.RUNNING.value:
            raise HTTPException(status_code=409, detail="Run is already executing")

        cur_settings: AppSettings = app.state.settings
        cfg = PipelineConfig(**run["config"])
        ckpt_path: Path | None = None
        if body.resume_checkpoint:
            ckpt_path = Path(body.resume_checkpoint)
        elif body.start_stage == StageName.GAUSSIAN_TRAIN.value:
            ckpt_dir = cur_settings.storage.checkpoints_dir / run["project_id"] / run_id / "checkpoints"
            if ckpt_dir.is_dir():
                pts = sorted(ckpt_dir.glob("ckpt_*.pt"))
                if pts:
                    ckpt_path = pts[-1]

        resumed = app.state.worker.submit_run(
            run["project_id"],
            cfg,
            start_stage=body.start_stage,
            resume_checkpoint=ckpt_path,
            run_id=run_id,
        )
        return {"run": resumed, "resume_checkpoint": str(ckpt_path) if ckpt_path else None}

    @app.get("/api/runs/{run_id}/viewer-manifest")
    def get_viewer_manifest(run_id: str) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        cur_settings: AppSettings = app.state.settings
        export_dir = cur_settings.storage.models_dir / run["project_id"] / run_id
        manifest_path = export_dir / "viewer_manifest.json"
        if not manifest_path.is_file():
            raise HTTPException(status_code=404, detail="Viewer manifest not ready for this run")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["asset_urls"] = {
            key: f"/api/runs/{run_id}/assets/{filename}"
            for key, filename in manifest.get("assets", {}).items()
        }
        return manifest

    @app.post("/api/runs/{run_id}/calibrate-scale")
    def api_calibrate_scale(run_id: str, body: ScaleCalibrationRequest) -> dict[str, Any]:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        cur_settings: AppSettings = app.state.settings
        run_dir = cur_settings.storage.datasets_dir / run["project_id"] / run_id
        export_dir = cur_settings.storage.models_dir / run["project_id"] / run_id
        try:
            cal = calibrate_dataset_scale(
                run_dir,
                export_dir,
                reference_distance_m=body.reference_distance_m,
                measured_distance_units=body.measured_distance_units,
            )
            return {"scale_calibration": cal.model_dump()}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}/assets/{asset_path:path}")
    def serve_run_asset(run_id: str, asset_path: str) -> FileResponse:
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Run not found")
        cur_settings: AppSettings = app.state.settings
        export_dir = (cur_settings.storage.models_dir / run["project_id"] / run_id).resolve()
        eval_dir = (cur_settings.storage.checkpoints_dir / run["project_id"] / run_id / "eval_renders").resolve()

        for base_dir in (export_dir, eval_dir):
            candidate = (base_dir / asset_path).resolve()
            if candidate.is_relative_to(base_dir) and candidate.is_file():
                return FileResponse(candidate)
        raise HTTPException(status_code=404, detail=f"Asset not found: {asset_path}")

    @app.get("/api/experiments")
    def api_list_experiments() -> dict[str, Any]:
        cur_settings: AppSettings = app.state.settings
        return {"experiments": list_experiments(cur_settings.storage.experiments_dir)}

    @app.get("/api/experiments/{experiment_id}")
    def api_get_experiment(experiment_id: str) -> dict[str, Any]:
        cur_settings: AppSettings = app.state.settings
        try:
            manifest = load_experiment_manifest(experiment_id, cur_settings.storage.experiments_dir)
            return manifest.model_dump()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/experiments/compare")
    def api_compare_experiments(body: CompareRequest) -> dict[str, Any]:
        cur_settings: AppSettings = app.state.settings
        try:
            return compare_experiments(body.experiment_ids, cur_settings.storage.experiments_dir)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    frontend_dist = app_settings.repo_root / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app
