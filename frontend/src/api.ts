import type {
  ExperimentSummary,
  HealthStatus,
  LogEvent,
  ProjectRecord,
  RunRecord,
  ViewerManifest,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const errText = await res.text();
    let msg = errText;
    try {
      const parsed = JSON.parse(errText);
      msg = parsed.detail || errText;
    } catch {
      // plain text
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => jsonFetch<HealthStatus>("/api/health"),
  getPresets: () => jsonFetch<{ presets: Record<string, Record<string, unknown>> }>("/api/presets"),
  getCaptureGuide: () => jsonFetch<{ markdown: string }>("/api/capture-guide"),
  getStorage: () => jsonFetch<Record<string, string>>("/api/settings/storage"),
  updateStorage: (storageDir: string) =>
    jsonFetch<Record<string, string>>("/api/settings/storage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ storage_dir: storageDir }),
    }),
  listProjects: () => jsonFetch<{ projects: ProjectRecord[] }>("/api/projects"),
  createProject: (name: string, description: string) =>
    jsonFetch<{ project: ProjectRecord }>("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, description }),
    }),
  getProject: (projectId: string) =>
    jsonFetch<{ project: ProjectRecord; runs: RunRecord[] }>(`/api/projects/${projectId}`),
  uploadVideo: (projectId: string, file: File, onProgress?: (pct: number) => void) =>
    new Promise<{ project: ProjectRecord }>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `/api/projects/${projectId}/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText));
        } else {
          try {
            const p = JSON.parse(xhr.responseText);
            reject(new Error(p.detail || xhr.responseText));
          } catch {
            reject(new Error(xhr.responseText || `Upload failed (${xhr.status})`));
          }
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    }),
  startRun: (projectId: string, preset: string, overrides: Record<string, unknown>) =>
    jsonFetch<{ run: RunRecord }>(`/api/projects/${projectId}/runs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset, overrides }),
    }),
  getRun: (runId: string) => jsonFetch<{ run: RunRecord }>(`/api/runs/${runId}`),
  getRunLogs: (runId: string) => jsonFetch<{ events: LogEvent[] }>(`/api/runs/${runId}/logs`),
  cancelRun: (runId: string) =>
    jsonFetch<{ cancel_requested: boolean; run: RunRecord }>(`/api/runs/${runId}/cancel`, {
      method: "POST",
    }),
  resumeRun: (runId: string, startStage = "gaussian_train") =>
    jsonFetch<{ run: RunRecord }>(`/api/runs/${runId}/resume`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ start_stage: startStage }),
    }),
  getViewerManifest: (runId: string) => jsonFetch<ViewerManifest>(`/api/runs/${runId}/viewer-manifest`),
  listExperiments: () => jsonFetch<{ experiments: ExperimentSummary[] }>("/api/experiments"),
  compareExperiments: (experimentIds: string[]) =>
    jsonFetch<Record<string, unknown>>("/api/experiments/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ experiment_ids: experimentIds }),
    }),
};
