from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from polycam_v2.api.app import create_app
from polycam_v2.config.settings import PipelineConfig, resolve_settings
from polycam_v2.core.contracts import EvaluationReport, ExperimentManifest, TrainingMetrics


def test_worker_job_lifecycle_and_manifest(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    app = create_app(settings)

    with TestClient(app) as client:
        proj = client.post("/api/projects", json={"name": "WorkerTest"}).json()["project"]
        pid = proj["project_id"]
        fake_video = tmp_path / "sample.mp4"
        fake_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

        settings.storage.models_dir.mkdir(parents=True, exist_ok=True)
        app.state.store.set_project_video(
            project_id=pid,
            video_filename="sample.mp4",
            video_path=fake_video,
            video_sha256="deadbeef1234",
            metadata={"display_width": 640, "display_height": 480, "avg_fps": 30.0, "duration_sec": 5.0},
        )

        def _fake_pipeline(**kwargs):
            listener = kwargs.get("event_listener")
            if listener:
                listener({"stage": "video_ingest", "stage_status": "completed", "message": "ok"})
                listener({"stage": "gaussian_train", "step": 100, "iterations": 100, "loss": 0.05, "num_gaussians": 500, "vram_mb": 42.0})
            out_dir = settings.storage.models_dir / pid / kwargs["run_id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = out_dir / "viewer_manifest.json"
            manifest_path.write_text('{"assets": {}, "num_gaussians": 500, "scene_to_viewer_matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}', encoding="utf-8")
            return ExperimentManifest(
                experiment_id="exp_mock_worker",
                project_id=pid,
                run_id=kwargs["run_id"],
                video_sha256="deadbeef1234",
                video_filename="sample.mp4",
                config=PipelineConfig().model_dump(),
                algorithms={"strategy": "default"},
                dependency_versions={"python": "3.14"},
                selected_frame_ids=["f0"],
                train_frame_ids=["f0"],
                val_frame_ids=[],
                total_duration_sec=1.2,
                training_metrics=TrainingMetrics(
                    trainer="gsplat",
                    strategy="default",
                    iterations_completed=100,
                    final_loss=0.05,
                    num_gaussians=500,
                    peak_vram_mb=42.0,
                    duration_sec=1.0,
                    raw_ply_path=str(out_dir / "raw.ply"),
                ),
                evaluation=EvaluationReport(
                    eval_split="train_fallback",
                    num_eval_views=1,
                    registration_ratio=1.0,
                    num_gaussians=500,
                ),
                artifacts={"viewer_manifest": str(manifest_path)},
            )

        with patch("polycam_v2.jobs.worker.run_reconstruction_pipeline", side_effect=_fake_pipeline):
            start_resp = client.post(f"/api/projects/{pid}/runs", json={"preset": "fast", "overrides": {}})
            assert start_resp.status_code == 200
            rid = start_resp.json()["run"]["run_id"]

            # Wait briefly for single-worker thread to finish
            import time
            for _ in range(40):
                r = client.get(f"/api/runs/{rid}").json()["run"]
                if r["status"] == "completed":
                    break
                time.sleep(0.05)

            assert r["status"] == "completed"
            assert r["experiment_id"] == "exp_mock_worker"
            assert r["progress"]["num_gaussians"] == 500

            vm = client.get(f"/api/runs/{rid}/viewer-manifest")
            assert vm.status_code == 200
            logs = client.get(f"/api/runs/{rid}/logs")
            assert logs.status_code == 200
            assert len(logs.json()["events"]) >= 2
