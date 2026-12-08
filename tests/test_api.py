from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from polycam_v2.api.app import create_app
from polycam_v2.config.settings import resolve_settings
from polycam_v2.core.contracts import ExperimentManifest
from polycam_v2.experiments.registry import save_experiment_manifest


def _create_tiny_mp4(ffmpeg_bin: str, dest: Path) -> None:
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=1.0:size=320x240:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        check=True,
    )


def test_api_project_upload_and_settings(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    app = create_app(settings)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        presets_resp = client.get("/api/presets")
        assert presets_resp.status_code == 200
        assert "balanced" in presets_resp.json()["presets"]

        p_resp = client.post("/api/projects", json={"name": "Living Room", "description": "Test scan"})
        assert p_resp.status_code == 200
        pid = p_resp.json()["project"]["project_id"]

        bad_up = client.post(
            f"/api/projects/{pid}/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert bad_up.status_code == 400

        if settings.tools.ffmpeg_bin:
            mp4 = tmp_path / "tiny.mp4"
            _create_tiny_mp4(settings.tools.ffmpeg_bin, mp4)
            with open(mp4, "rb") as f:
                up = client.post(
                    f"/api/projects/{pid}/upload",
                    files={"file": ("tiny.mp4", f, "video/mp4")},
                )
            assert up.status_code == 200
            proj = up.json()["project"]
            assert proj["video_metadata"]["display_width"] == 320
            assert proj["video_metadata"]["display_height"] == 240

        detail = client.get(f"/api/projects/{pid}")
        assert detail.status_code == 200
        assert detail.json()["project"]["name"] == "Living Room"


def test_api_experiments_and_asset_traversal_guard(tmp_path: Path) -> None:
    settings = resolve_settings(tmp_path / "storage")
    run_dir = settings.storage.datasets_dir / "p1" / "r1"
    run_dir.mkdir(parents=True, exist_ok=True)
    m1 = ExperimentManifest(
        experiment_id="exp_001",
        project_id="p1",
        run_id="r1",
        video_sha256="abc123",
        video_filename="room.mp4",
        config={"preset": "fast"},
        algorithms={"strategy": "default"},
        dependency_versions={"python": "3.14"},
        selected_frame_ids=["f0", "f1"],
        train_frame_ids=["f0"],
        val_frame_ids=["f1"],
        total_duration_sec=10.0,
    )
    m2 = m1.model_copy(update={"experiment_id": "exp_002", "run_id": "r2", "total_duration_sec": 12.5})
    save_experiment_manifest(m1, run_dir, settings.storage.experiments_dir)
    save_experiment_manifest(m2, run_dir, settings.storage.experiments_dir)

    app = create_app(settings)
    with TestClient(app) as client:
        exps = client.get("/api/experiments")
        assert exps.status_code == 200
        assert len(exps.json()["experiments"]) == 2

        cmp_resp = client.post("/api/experiments/compare", json={"experiment_ids": ["exp_001", "exp_002"]})
        assert cmp_resp.status_code == 200
        assert cmp_resp.json()["same_source_video"] is True

        proj = client.post("/api/projects", json={"name": "GuardTest"}).json()["project"]
        run = app.state.store.create_run(proj["project_id"], {"preset": "fast"})
        trav = client.get(f"/api/runs/{run['run_id']}/assets/../../polycam_v2.db")
        assert trav.status_code == 404
