import { useEffect, useState } from "react";
import { api } from "./api";
import { SplatViewer } from "./components/SplatViewer";
import type {
  ExperimentSummary,
  HealthStatus,
  LogEvent,
  ProjectRecord,
  RunRecord,
  ViewerManifest,
} from "./types";

const STAGES = [
  "video_ingest",
  "video_metadata",
  "frame_extract",
  "frame_quality",
  "keyframe_select",
  "pose_estimate",
  "sparse_geometry",
  "dense_geometry",
  "gaussian_init",
  "gaussian_train",
  "validation",
  "mesh_generation",
  "asset_export",
  "visualization_prep",
];

type Tab = "workspace" | "viewer" | "experiments" | "guide";

export default function App() {
  const [tab, setTab] = useState<Tab>("workspace");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [projects, setProjects] = useState<ProjectRecord[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null);
  const [projectRuns, setProjectRuns] = useState<RunRecord[]>([]);
  const [activeRun, setActiveRun] = useState<RunRecord | null>(null);
  const [logs, setLogs] = useState<LogEvent[]>([]);
  const [presets, setPresets] = useState<Record<string, Record<string, unknown>>>({});
  const [captureGuide, setCaptureGuide] = useState<string>("");
  const [viewerManifest, setViewerManifest] = useState<ViewerManifest | null>(null);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [selectedExpIds, setSelectedExpIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<Record<string, unknown> | null>(null);

  // Create project form
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uiError, setUiError] = useState<string | null>(null);

  // Reconstruction configuration state
  const [preset, setPreset] = useState("balanced");
  const [targetFps, setTargetFps] = useState(2.5);
  const [maxFrames, setMaxFrames] = useState(150);
  const [frameSelector, setFrameSelector] = useState("quality_aware");
  const [featureType, setFeatureType] = useState("SIFT");
  const [matcherType, setMatcherType] = useState("sequential");
  const [mapperType, setMapperType] = useState("incremental");
  const [resolution, setResolution] = useState(1024);
  const [iterations, setIterations] = useState(7000);
  const [maxGaussians, setMaxGaussians] = useState(900000);
  const [strategy, setStrategy] = useState("default");
  const [absgrad, setAbsgrad] = useState(false);
  const [antialiased, setAntialiased] = useState(true);
  const [shDegree, setShDegree] = useState(1);
  const [progressiveRes, setProgressiveRes] = useState(false);
  const [imageCacheMode, setImageCacheMode] = useState("auto");
  const [enableDense, setEnableDense] = useState(false);
  const [enableMesh, setEnableMesh] = useState(true);
  const [storageInput, setStorageInput] = useState("");

  const refreshAll = async () => {
    try {
      const [h, pList, pr, exps] = await Promise.all([
        api.getHealth(),
        api.listProjects(),
        api.getPresets(),
        api.listExperiments(),
      ]);
      setHealth(h);
      setStorageInput(h.storage_root);
      setProjects(pList.projects);
      setPresets(pr.presets);
      setExperiments(exps.experiments);
      if (!selectedProjectId && pList.projects.length > 0) {
        setSelectedProjectId(pList.projects[0].project_id);
      }
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    refreshAll();
    api.getCaptureGuide().then((g) => setCaptureGuide(g.markdown)).catch(() => {});
  }, []);

  useEffect(() => {
    const p = presets[preset];
    if (!p) return;
    if (typeof p.target_fps === "number") setTargetFps(p.target_fps);
    if (typeof p.max_frames === "number") setMaxFrames(p.max_frames);
    if (typeof p.frame_selector === "string") setFrameSelector(p.frame_selector);
    if (typeof p.colmap_feature_type === "string") setFeatureType(p.colmap_feature_type);
    if (typeof p.colmap_matcher_type === "string") setMatcherType(p.colmap_matcher_type);
    if (typeof p.colmap_mapper_type === "string") setMapperType(p.colmap_mapper_type);
    if (typeof p.training_resolution === "number") setResolution(p.training_resolution);
    if (typeof p.iterations === "number") setIterations(p.iterations);
    if (typeof p.max_gaussians === "number") setMaxGaussians(p.max_gaussians);
    if (typeof p.strategy === "string") setStrategy(p.strategy);
    if (typeof p.absgrad === "boolean") setAbsgrad(p.absgrad);
    if (typeof p.antialiased === "boolean") setAntialiased(p.antialiased);
    if (typeof p.sh_degree === "number") setShDegree(p.sh_degree);
    setProgressiveRes(typeof p.progressive_resolution === "boolean" ? p.progressive_resolution : false);
    setImageCacheMode(typeof p.image_cache_mode === "string" ? p.image_cache_mode : "auto");
    if (typeof p.enable_dense === "boolean") setEnableDense(p.enable_dense);
    if (typeof p.enable_mesh === "boolean") setEnableMesh(p.enable_mesh);
  }, [preset, presets]);

  const loadProjectDetail = async (pid: string) => {
    try {
      const detail = await api.getProject(pid);
      setProjectRuns(detail.runs);
      if (detail.runs.length > 0) {
        setActiveRun(detail.runs[0]);
      } else {
        setActiveRun(null);
        setLogs([]);
      }
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  useEffect(() => {
    if (selectedProjectId) loadProjectDetail(selectedProjectId);
  }, [selectedProjectId]);

  useEffect(() => {
    if (!activeRun) return;
    api.getRunLogs(activeRun.run_id).then((r) => setLogs(r.events)).catch(() => {});

    if (activeRun.status !== "queued" && activeRun.status !== "running") return;

    const timer = window.setInterval(async () => {
      try {
        const [{ run }, logRes, h] = await Promise.all([
          api.getRun(activeRun.run_id),
          api.getRunLogs(activeRun.run_id),
          api.getHealth(),
        ]);
        setActiveRun(run);
        setLogs(logRes.events);
        setHealth(h);
        if (run.status === "completed" || run.status === "failed" || run.status === "cancelled") {
          window.clearInterval(timer);
          refreshAll();
          if (selectedProjectId) loadProjectDetail(selectedProjectId);
        }
      } catch {
        // ignore transient polling error
      }
    }, 1500);

    return () => window.clearInterval(timer);
  }, [activeRun?.run_id, activeRun?.status]);

  const selectedProject = projects.find((p) => p.project_id === selectedProjectId) || null;

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setUiError(null);
    try {
      const res = await api.createProject(newName.trim(), newDesc.trim());
      setNewName("");
      setNewDesc("");
      await refreshAll();
      setSelectedProjectId(res.project.project_id);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUpload = async (file: File | undefined) => {
    if (!file || !selectedProjectId) return;
    setUiError(null);
    setUploadPct(0);
    try {
      await api.uploadVideo(selectedProjectId, file, setUploadPct);
      setUploadPct(null);
      await refreshAll();
      await loadProjectDetail(selectedProjectId);
    } catch (err) {
      setUploadPct(null);
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStartRun = async () => {
    if (!selectedProjectId) return;
    setUiError(null);
    try {
      const res = await api.startRun(selectedProjectId, preset, {
        target_fps: targetFps,
        max_frames: maxFrames,
        frame_selector: frameSelector,
        colmap_feature_type: featureType,
        colmap_matcher_type: matcherType,
        colmap_mapper_type: mapperType,
        training_resolution: resolution,
        iterations,
        max_gaussians: maxGaussians,
        strategy,
        absgrad,
        antialiased,
        sh_degree: shDegree,
        progressive_resolution: progressiveRes,
        image_cache_mode: imageCacheMode,
        enable_dense: enableDense,
        depth_backend: enableDense ? "colmap_mvs" : "none",
        enable_mesh: enableMesh,
      });
      setActiveRun(res.run);
      await loadProjectDetail(selectedProjectId);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleOpenViewer = async (runId: string) => {
    setUiError(null);
    try {
      const vm = await api.getViewerManifest(runId);
      setViewerManifest(vm);
      setTab("viewer");
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCompare = async () => {
    if (selectedExpIds.length < 2) return;
    setUiError(null);
    try {
      const cmp = await api.compareExperiments(selectedExpIds);
      setComparison(cmp);
    } catch (err) {
      setUiError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>Polycam V2</h1>
          <nav className="nav-tabs">
            <button className={`tab-btn ${tab === "workspace" ? "active" : ""}`} onClick={() => setTab("workspace")}>
              Projects &amp; Processing
            </button>
            <button
              className={`tab-btn ${tab === "viewer" ? "active" : ""}`}
              onClick={() => setTab("viewer")}
              disabled={!viewerManifest}
            >
              3D Viewer
            </button>
            <button
              className={`tab-btn ${tab === "experiments" ? "active" : ""}`}
              onClick={() => {
                api.listExperiments().then((r) => setExperiments(r.experiments)).catch(() => {});
                setTab("experiments");
              }}
            >
              Experiments ({experiments.length})
            </button>
            <button className={`tab-btn ${tab === "guide" ? "active" : ""}`} onClick={() => setTab("guide")}>
              Capture Guide
            </button>
          </nav>
        </div>

        <div className="health-bar">
          {health && (
            <>
              <span className={`pill ${health.tools.ffmpeg && health.tools.colmap && health.tools.splat_python ? "ok" : "err"}`}>
                Tools: {health.tools.ffmpeg && health.tools.colmap && health.tools.splat_python ? "Ready" : "Incomplete"}
              </span>
              {health.cpu_pct !== undefined && health.ram_used_gb !== undefined && (
                <span className="pill">
                  CPU {health.cpu_pct}% | RAM {health.ram_used_gb}/{health.ram_total_gb} GB
                </span>
              )}
              {health.gpu && (
                <span className="pill">
                  {health.gpu.name}: {(health.gpu.memory_used_mb / 1024).toFixed(1)}/{(health.gpu.memory_total_mb / 1024).toFixed(1)} GB | {health.gpu.utilization_pct ?? 0}% | {health.gpu.temperature_c ?? "?"}°C
                </span>
              )}
              <span className={`pill ${health.disk_free_gb < 20 ? "warn" : ""}`}>Disk Free: {health.disk_free_gb} GB</span>
            </>
          )}
        </div>
      </header>

      <main className="main-content">
        {uiError && <div className="error-banner">{uiError}</div>}

        {tab === "workspace" && (
          <div className="grid-2">
            {/* Left Sidebar: Projects & Storage */}
            <div style={{ display: "grid", gap: 16 }}>
              <section className="card">
                <h2>New Project</h2>
                <form onSubmit={handleCreateProject} style={{ display: "grid", gap: 8 }}>
                  <input
                    type="text"
                    placeholder="Project name (e.g., Living Room)"
                    value={newName}
                    onChange={(e) => setNewName(e.target.value)}
                  />
                  <input
                    type="text"
                    placeholder="Notes (optional)"
                    value={newDesc}
                    onChange={(e) => setNewDesc(e.target.value)}
                  />
                  <button className="btn" type="submit">
                    Create Project
                  </button>
                </form>
              </section>

              <section className="card">
                <h2>Projects ({projects.length})</h2>
                <div className="project-list">
                  {projects.length === 0 && <div style={{ color: "var(--muted)" }}>No projects yet. Create one above.</div>}
                  {projects.map((p) => (
                    <div
                      key={p.project_id}
                      className={`project-item ${p.project_id === selectedProjectId ? "selected" : ""}`}
                      onClick={() => setSelectedProjectId(p.project_id)}
                    >
                      <div>
                        <div style={{ fontWeight: 600 }}>{p.name}</div>
                        <div style={{ fontSize: 12, color: "var(--muted)" }}>
                          {p.video_filename || "No video"}
                        </div>
                      </div>
                      <span
                        className={`pill ${
                          p.status === "completed" ? "ok" : p.status === "failed" ? "err" : "warn"
                        }`}
                      >
                        {p.status}
                      </span>
                    </div>
                  ))}
                </div>
              </section>

              <section className="card">
                <h3>Storage Root</h3>
                <div className="row">
                  <input
                    type="text"
                    value={storageInput}
                    onChange={(e) => setStorageInput(e.target.value)}
                  />
                  <button
                    className="btn btn-secondary"
                    onClick={async () => {
                      try {
                        await api.updateStorage(storageInput);
                        await refreshAll();
                      } catch (err) {
                        setUiError(err instanceof Error ? err.message : String(err));
                      }
                    }}
                  >
                    Apply Path
                  </button>
                </div>
              </section>
            </div>

            {/* Right Main Panel: Video Upload, Config, Processing */}
            <div style={{ display: "grid", gap: 16 }}>
              {!selectedProject ? (
                <div className="card">Select or create a project to begin.</div>
              ) : (
                <>
                  <section className="card">
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <div>
                        <h2 style={{ marginBottom: 4 }}>{selectedProject.name}</h2>
                        <div style={{ color: "var(--muted)", fontSize: 12 }}>
                          ID: {selectedProject.project_id}
                        </div>
                      </div>
                      <label className="btn">
                        Upload MP4 / MOV
                        <input
                          type="file"
                          accept=".mp4,.mov,video/mp4,video/quicktime"
                          style={{ display: "none" }}
                          onChange={(e) => handleUpload(e.target.files?.[0])}
                        />
                      </label>
                    </div>

                    {uploadPct !== null && (
                      <div style={{ marginTop: 10 }}>Uploading video: {uploadPct}%</div>
                    )}

                    {selectedProject.video_metadata && (
                      <div className="metrics-grid" style={{ marginTop: 12, marginBottom: 0 }}>
                        <div className="metric-box">
                          <div className="metric-label">File</div>
                          <div className="metric-val" style={{ fontSize: 13 }}>
                            {selectedProject.video_metadata.filename}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Resolution</div>
                          <div className="metric-val">
                            {selectedProject.video_metadata.display_width}x
                            {selectedProject.video_metadata.display_height}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Duration / FPS</div>
                          <div className="metric-val">
                            {selectedProject.video_metadata.duration_sec.toFixed(1)}s @{" "}
                            {selectedProject.video_metadata.avg_fps.toFixed(1)}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Codec / Rotation</div>
                          <div className="metric-val">
                            {selectedProject.video_metadata.codec_name} ({selectedProject.video_metadata.rotation_deg}°)
                          </div>
                        </div>
                      </div>
                    )}
                  </section>

                  <section className="card">
                    <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                      <h2 style={{ margin: 0 }}>Reconstruction Configuration</h2>
                      <button
                        className="btn"
                        disabled={!selectedProject.video_path || activeRun?.status === "running"}
                        onClick={handleStartRun}
                      >
                        Start Reconstruction
                      </button>
                    </div>

                    <div className="form-grid">
                      <div className="field">
                        <label>Preset</label>
                        <select value={preset} onChange={(e) => setPreset(e.target.value)}>
                          {Object.keys(presets).map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="field">
                        <label>Extraction FPS</label>
                        <input
                          type="number"
                          step={0.5}
                          min={0.5}
                          max={30}
                          value={targetFps}
                          onChange={(e) => setTargetFps(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>Max Keyframes</label>
                        <input
                          type="number"
                          min={8}
                          max={5000}
                          value={maxFrames}
                          onChange={(e) => setMaxFrames(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>Keyframe Selector</label>
                        <select value={frameSelector} onChange={(e) => setFrameSelector(e.target.value)}>
                          <option value="quality_aware">quality_aware</option>
                          <option value="uniform">uniform</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>Features</label>
                        <select value={featureType} onChange={(e) => setFeatureType(e.target.value)}>
                          <option value="SIFT">SIFT</option>
                          <option value="ALIKED">ALIKED (ONNX)</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>Matcher</label>
                        <select value={matcherType} onChange={(e) => setMatcherType(e.target.value)}>
                          <option value="sequential">sequential</option>
                          <option value="exhaustive">exhaustive</option>
                          <option value="vocab_tree">vocab_tree</option>
                          <option value="sift_lightglue">sift_lightglue</option>
                          <option value="aliked_lightglue">aliked_lightglue</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>SfM Mapper</label>
                        <select value={mapperType} onChange={(e) => setMapperType(e.target.value)}>
                          <option value="incremental">incremental</option>
                          <option value="global">global (GLOMAP)</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>Training Max Edge (px)</label>
                        <input
                          type="number"
                          step={64}
                          min={256}
                          max={4096}
                          value={resolution}
                          onChange={(e) => setResolution(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>Iterations</label>
                        <input
                          type="number"
                          step={1000}
                          min={200}
                          max={200000}
                          value={iterations}
                          onChange={(e) => setIterations(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>Gaussian Budget</label>
                        <input
                          type="number"
                          step={100000}
                          min={10000}
                          max={12000000}
                          value={maxGaussians}
                          onChange={(e) => setMaxGaussians(Number(e.target.value))}
                        />
                      </div>
                      <div className="field">
                        <label>Densification Strategy</label>
                        <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                          <option value="default">default (3DGS)</option>
                          <option value="mcmc">mcmc (Bounded)</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>SH Degree</label>
                        <select value={shDegree} onChange={(e) => setShDegree(Number(e.target.value))}>
                          <option value={0}>0 (Diffuse)</option>
                          <option value={1}>1 (Fast)</option>
                          <option value={2}>2 (High Detail)</option>
                          <option value={3}>3 (Max Fidelity)</option>
                        </select>
                      </div>
                      <div className="field">
                        <label>Image Cache</label>
                        <select value={imageCacheMode} onChange={(e) => setImageCacheMode(e.target.value)}>
                          <option value="auto">auto (Hardware Aware)</option>
                          <option value="gpu_uint8">gpu_uint8 (VRAM)</option>
                          <option value="cpu_pinned">cpu_pinned (RAM)</option>
                          <option value="disk">disk (Low RAM)</option>
                        </select>
                      </div>
                      <label className="checkbox-row">
                        <input type="checkbox" checked={absgrad} onChange={(e) => setAbsgrad(e.target.checked)} />
                        AbsGS (absgrad)
                      </label>
                      <label className="checkbox-row">
                        <input type="checkbox" checked={antialiased} onChange={(e) => setAntialiased(e.target.checked)} />
                        Mip-Splatting
                      </label>
                      <label className="checkbox-row">
                        <input type="checkbox" checked={progressiveRes} onChange={(e) => setProgressiveRes(e.target.checked)} />
                        Progressive Resolution
                      </label>
                      <label className="checkbox-row">
                        <input type="checkbox" checked={enableDense} onChange={(e) => setEnableDense(e.target.checked)} />
                        COLMAP MVS Dense
                      </label>
                      <label className="checkbox-row">
                        <input type="checkbox" checked={enableMesh} onChange={(e) => setEnableMesh(e.target.checked)} />
                        Generate Mesh (GLB)
                      </label>
                    </div>
                  </section>

                  {activeRun && (
                    <section className="card">
                      <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                        <div>
                          <h2 style={{ marginBottom: 2 }}>
                            Run: {activeRun.run_id}{" "}
                            <span
                              className={`pill ${
                                activeRun.status === "completed"
                                  ? "ok"
                                  : activeRun.status === "failed"
                                  ? "err"
                                  : "warn"
                              }`}
                            >
                              {activeRun.status}
                            </span>
                          </h2>
                          <div style={{ fontSize: 12, color: "var(--muted)" }}>
                            Current stage: {activeRun.current_stage || "idle"}
                          </div>
                        </div>

                        <div className="row">
                          {(activeRun.status === "running" || activeRun.status === "queued") && (
                            <button className="btn btn-danger" onClick={() => api.cancelRun(activeRun.run_id)}>
                              Cancel
                            </button>
                          )}
                          {(activeRun.status === "cancelled" || activeRun.status === "failed") && (
                            <button
                              className="btn btn-secondary"
                              onClick={() => api.resumeRun(activeRun.run_id, "gaussian_train")}
                            >
                              Resume Training
                            </button>
                          )}
                          {activeRun.status === "completed" && (
                            <button className="btn" onClick={() => handleOpenViewer(activeRun.run_id)}>
                              Open 3D Viewer
                            </button>
                          )}
                        </div>
                      </div>

                      {activeRun.error_message && (
                        <div className="error-banner">{activeRun.error_message}</div>
                      )}

                      <div className="stage-list">
                        {STAGES.map((st) => {
                          const state = activeRun.stage_states[st] || (activeRun.current_stage === st ? "started" : "pending");
                          return (
                            <div key={st} className={`stage-chip ${state}`}>
                              <span>{st}</span>
                              <span>{state}</span>
                            </div>
                          );
                        })}
                      </div>

                      <div className="metrics-grid">
                        <div className="metric-box">
                          <div className="metric-label">Extracted Frames</div>
                          <div className="metric-val">{activeRun.progress.extracted_frames ?? "—"}</div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Registered Frames</div>
                          <div className="metric-val">
                            {activeRun.progress.registered_frames !== undefined
                              ? `${activeRun.progress.registered_frames}/${activeRun.progress.selected_frames ?? "?"}`
                              : "—"}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Iteration / Speed</div>
                          <div className="metric-val">
                            {activeRun.progress.train_step !== undefined
                              ? `${activeRun.progress.train_step}/${activeRun.progress.train_iterations}${activeRun.progress.iter_per_sec ? ` (${activeRun.progress.iter_per_sec} it/s)` : ""}`
                              : "—"}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Gaussians / Ckpt</div>
                          <div className="metric-val">
                            {activeRun.progress.num_gaussians?.toLocaleString() ?? "—"}
                            {activeRun.progress.last_checkpoint_step ? ` (ckpt @ ${activeRun.progress.last_checkpoint_step})` : ""}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Train Loss / PSNR</div>
                          <div className="metric-val">
                            {activeRun.progress.loss !== undefined
                              ? `${activeRun.progress.loss} / ${activeRun.progress.train_psnr ?? "?"}dB`
                              : "—"}
                          </div>
                        </div>
                        <div className="metric-box">
                          <div className="metric-label">Worker VRAM (Peak)</div>
                          <div className="metric-val">
                            {activeRun.progress.vram_mb !== undefined
                              ? `${activeRun.progress.vram_mb} MB (${activeRun.progress.peak_vram_mb ?? "?"})`
                              : "—"}
                          </div>
                        </div>
                      </div>

                      <div className="log-box">
                        {logs.length === 0
                          ? "Waiting for log events..."
                          : logs
                              .map((l) => `[${l.timestamp.slice(11, 19)}] [${l.level}] [${l.stage || "sys"}] ${l.message}`)
                              .join("\n")}
                      </div>
                    </section>
                  )}

                  {projectRuns.length > 0 && (
                    <section className="card">
                      <h3>Run History</h3>
                      <table>
                        <thead>
                          <tr>
                            <th>Run ID</th>
                            <th>Status</th>
                            <th>Preset</th>
                            <th>Created</th>
                            <th>Actions</th>
                          </tr>
                        </thead>
                        <tbody>
                          {projectRuns.map((r) => (
                            <tr key={r.run_id}>
                              <td>{r.run_id}</td>
                              <td>{r.status}</td>
                              <td>{String(r.config.preset || "")}</td>
                              <td>{r.created_at.slice(0, 19).replace("T", " ")}</td>
                              <td className="row">
                                <button className="btn btn-secondary" onClick={() => setActiveRun(r)}>
                                  Inspect
                                </button>
                                {r.status === "completed" && (
                                  <button className="btn" onClick={() => handleOpenViewer(r.run_id)}>
                                    3D View
                                  </button>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </section>
                  )}
                </>
              )}
            </div>
          </div>
        )}

        {tab === "viewer" && viewerManifest && <SplatViewer manifest={viewerManifest} />}

        {tab === "experiments" && (
          <div style={{ display: "grid", gap: 16 }}>
            <section className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                <h2 style={{ margin: 0 }}>Experiment Registry</h2>
                <button
                  className="btn"
                  disabled={selectedExpIds.length < 2}
                  onClick={handleCompare}
                >
                  Compare Selected ({selectedExpIds.length})
                </button>
              </div>
              <table>
                <thead>
                  <tr>
                    <th>Pick</th>
                    <th>Experiment</th>
                    <th>Video</th>
                    <th>Preset / Strategy</th>
                    <th>Reg %</th>
                    <th>Val PSNR</th>
                    <th>Val SSIM</th>
                    <th>Splats</th>
                    <th>Peak VRAM</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {experiments.map((e) => (
                    <tr key={e.experiment_id}>
                      <td>
                        <input
                          type="checkbox"
                          checked={selectedExpIds.includes(e.experiment_id)}
                          onChange={(ev) => {
                            if (ev.target.checked) {
                              setSelectedExpIds((prev) => [...prev, e.experiment_id]);
                            } else {
                              setSelectedExpIds((prev) => prev.filter((x) => x !== e.experiment_id));
                            }
                          }}
                        />
                      </td>
                      <td>{e.experiment_id}</td>
                      <td>{e.video_filename}</td>
                      <td>
                        {e.preset} / {e.algorithms.strategy} (abs={e.algorithms.absgrad})
                      </td>
                      <td>{e.registration_ratio !== null ? `${(e.registration_ratio * 100).toFixed(0)}%` : "—"}</td>
                      <td>{e.val_psnr ?? "—"}</td>
                      <td>{e.val_ssim ?? "—"}</td>
                      <td>{e.num_gaussians?.toLocaleString() ?? "—"}</td>
                      <td>{e.peak_vram_mb ? `${e.peak_vram_mb.toFixed(0)} MB` : "—"}</td>
                      <td>{e.total_duration_sec.toFixed(1)}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>

            {comparison && (
              <section className="card">
                <h3>Run Comparison</h3>
                <pre className="log-box" style={{ height: 280 }}>
                  {JSON.stringify(comparison, null, 2)}
                </pre>
              </section>
            )}
          </div>
        )}

        {tab === "guide" && (
          <section className="card">
            <pre style={{ whiteSpace: "pre-wrap", fontFamily: "inherit" }}>{captureGuide}</pre>
          </section>
        )}
      </main>
    </div>
  );
}
