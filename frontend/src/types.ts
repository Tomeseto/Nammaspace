export interface HealthStatus {
  status: string;
  storage_root: string;
  disk_free_gb: number;
  disk_total_gb: number;
  cpu_pct?: number;
  cpu_cores?: number;
  cpu_threads?: number;
  ram_used_gb?: number;
  ram_available_gb?: number;
  ram_total_gb?: number;
  budget?: {
    vram_budget_gb: number;
    ram_budget_gb: number;
    recommended_preset: string;
    recommended_image_cache_mode: string;
    max_safe_gaussians: number;
    notes?: string[];
  };
  tools: Record<string, boolean>;
  gpu: {
    name: string;
    driver_version?: string | null;
    memory_used_mb: number;
    memory_free_mb?: number;
    memory_total_mb: number;
    temperature_c: number | null;
    utilization_pct: number | null;
    power_draw_w?: number | null;
    power_limit_w?: number | null;
  } | null;
}

export interface VideoMetadata {
  filename: string;
  file_size_bytes: number;
  sha256: string;
  container_format: string;
  codec_name: string;
  width: number;
  height: number;
  display_width: number;
  display_height: number;
  rotation_deg: number;
  fps: number;
  avg_fps: number;
  duration_sec: number;
  estimated_frame_count: number;
  camera_make?: string | null;
  camera_model?: string | null;
}

export interface RunProgress {
  extracted_frames?: number;
  selected_frames?: number;
  registered_frames?: number;
  train_step?: number;
  train_iterations?: number;
  loss?: number;
  train_psnr?: number;
  num_gaussians?: number;
  vram_mb?: number;
  peak_vram_mb?: number;
  iter_per_sec?: number;
  res_scale?: number;
  last_checkpoint_step?: number;
}

export interface RunRecord {
  run_id: string;
  project_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  current_stage: string | null;
  stage_states: Record<string, string>;
  config: Record<string, unknown>;
  progress: RunProgress;
  experiment_id: string | null;
  viewer_manifest_path: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface ProjectRecord {
  project_id: string;
  name: string;
  description: string;
  video_filename: string | null;
  video_path: string | null;
  video_sha256: string | null;
  video_metadata: VideoMetadata | null;
  status: string;
  latest_run_id: string | null;
  latest_run?: RunRecord | null;
  created_at: string;
  updated_at: string;
}

export interface LogEvent {
  timestamp: string;
  level: string;
  stage: string | null;
  message: string;
  data?: Record<string, unknown>;
}

export interface ViewerManifest {
  schema_version: string;
  dataset_id: string;
  project_id: string;
  run_id: string;
  coordinate_convention: string;
  viewer_coordinate_convention: string;
  scene_to_viewer_matrix: number[][];
  scale_calibration: {
    is_metric: boolean;
    scale_factor: number;
    method: string;
    note: string;
  };
  num_gaussians: number;
  assets: Record<string, string>;
  asset_urls: Record<string, string>;
  floor_plane?: {
    detected: boolean;
    floor_y_viewer: number;
    inlier_count: number;
  } | null;
}

export interface ExperimentSummary {
  experiment_id: string;
  project_id: string;
  run_id: string;
  created_at: string;
  video_sha256: string;
  video_filename: string;
  preset: string | null;
  algorithms: Record<string, string>;
  registration_ratio: number | null;
  val_psnr: number | null;
  val_ssim: number | null;
  val_lpips: number | null;
  num_gaussians: number | null;
  peak_vram_mb: number | null;
  total_duration_sec: number;
}
