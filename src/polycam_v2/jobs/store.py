from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from ..core.contracts import JobStatus, utc_now_iso


class ProjectJobStore:
    """Thread-safe SQLite store for Polycam V2 projects, runs, stage states, and telemetry."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    project_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    video_filename TEXT,
                    video_path TEXT,
                    video_sha256 TEXT,
                    video_metadata_json TEXT,
                    status TEXT NOT NULL DEFAULT 'created',
                    latest_run_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_stage TEXT,
                    stage_states_json TEXT NOT NULL DEFAULT '{}',
                    config_json TEXT NOT NULL,
                    progress_json TEXT NOT NULL DEFAULT '{}',
                    experiment_id TEXT,
                    viewer_manifest_path TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
                );
                """
            )

    def _row_to_project(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["video_metadata"] = json.loads(d.pop("video_metadata_json")) if d.get("video_metadata_json") else None
        return d

    def _row_to_run(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["stage_states"] = json.loads(d.pop("stage_states_json") or "{}")
        d["config"] = json.loads(d.pop("config_json") or "{}")
        d["progress"] = json.loads(d.pop("progress_json") or "{}")
        return d

    def create_project(self, name: str, description: str = "", project_id: str | None = None) -> dict[str, Any]:
        pid = project_id or f"proj_{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO projects (project_id, name, description, status, created_at, updated_at)
                VALUES (?, ?, ?, 'awaiting_video', ?, ?)
                """,
                (pid, name, description, now, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (pid,)).fetchone()
        assert row is not None
        return self._row_to_project(row)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        return self._row_to_project(row) if row else None

    def list_projects(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
            projects = [self._row_to_project(r) for r in rows]
            for proj in projects:
                if proj.get("latest_run_id"):
                    r_row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (proj["latest_run_id"],)).fetchone()
                    proj["latest_run"] = self._row_to_run(r_row) if r_row else None
                else:
                    proj["latest_run"] = None
        return projects

    def set_project_video(
        self,
        project_id: str,
        video_filename: str,
        video_path: Path,
        video_sha256: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE projects
                SET video_filename = ?, video_path = ?, video_sha256 = ?, video_metadata_json = ?,
                    status = 'ready', updated_at = ?
                WHERE project_id = ?
                """,
                (video_filename, str(video_path), video_sha256, json.dumps(metadata), now, project_id),
            )
            row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        if not row:
            raise KeyError(f"Project not found: {project_id}")
        return self._row_to_project(row)

    def create_run(self, project_id: str, config: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
        rid = run_id or f"run_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (run_id, project_id, status, config_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rid, project_id, JobStatus.QUEUED.value, json.dumps(config), now),
            )
            conn.execute(
                "UPDATE projects SET latest_run_id = ?, status = ?, updated_at = ? WHERE project_id = ?",
                (rid, JobStatus.QUEUED.value, now, project_id),
            )
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (rid,)).fetchone()
        assert row is not None
        return self._row_to_run(row)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_run(row) if row else None

    def list_runs_for_project(self, project_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_run(
        self,
        run_id: str,
        status: JobStatus | str | None = None,
        current_stage: str | None = None,
        stage_states: dict[str, Any] | None = None,
        progress_patch: dict[str, Any] | None = None,
        experiment_id: str | None = None,
        viewer_manifest_path: str | None = None,
        error_message: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                raise KeyError(f"Run not found: {run_id}")
            cur = self._row_to_run(row)
            merged_stages = dict(cur["stage_states"])
            if stage_states:
                merged_stages.update(stage_states)
            merged_progress = dict(cur["progress"])
            if progress_patch:
                merged_progress.update(progress_patch)

            new_status = status.value if isinstance(status, JobStatus) else (status or cur["status"])
            new_stage = current_stage if current_stage is not None else cur["current_stage"]
            new_exp = experiment_id if experiment_id is not None else cur["experiment_id"]
            new_vm = viewer_manifest_path if viewer_manifest_path is not None else cur["viewer_manifest_path"]
            new_err = error_message if error_message is not None else cur["error_message"]
            new_start = started_at if started_at is not None else cur["started_at"]
            new_fin = finished_at if finished_at is not None else cur["finished_at"]

            conn.execute(
                """
                UPDATE runs
                SET status = ?, current_stage = ?, stage_states_json = ?, progress_json = ?,
                    experiment_id = ?, viewer_manifest_path = ?, error_message = ?,
                    started_at = ?, finished_at = ?
                WHERE run_id = ?
                """,
                (
                    new_status,
                    new_stage,
                    json.dumps(merged_stages),
                    json.dumps(merged_progress),
                    new_exp,
                    new_vm,
                    new_err,
                    new_start,
                    new_fin,
                    run_id,
                ),
            )
            conn.execute(
                "UPDATE projects SET status = ?, updated_at = ? WHERE project_id = ?",
                (new_status, utc_now_iso(), cur["project_id"]),
            )
            updated = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert updated is not None
        return self._row_to_run(updated)
