from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config.hardware import get_cached_resource_budget
from ..config.settings import AppSettings, PipelineConfig
from ..core.contracts import (
    CameraPose,
    PoseValidationReport,
    ReconstructionDataset,
    SparsePointCloudInfo,
    StageName,
    StageResult,
    ValidationIssue,
)
from ..core.interfaces import FeatureMatcher, PoseEstimator, ProgressCallback
from ..core.logging_utils import RunLogger
from ..core.transforms import (
    compute_scene_to_viewer_matrix,
    compute_trajectory_stats,
    scale_intrinsics,
    validate_se3,
)
from .colmap_io import load_colmap_model, write_ply_xyzrgb


class PoseEstimationError(RuntimeError):
    """Raised when camera pose estimation fails validation catastrophically."""

    def __init__(self, message: str, report: PoseValidationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


@lru_cache(maxsize=4)
def _onnx_cuda_provider_available(colmap_bin: str) -> bool:
    """Check whether CUDA 12 + cuDNN 9 DLLs required by COLMAP's onnxruntime_providers_cuda.dll are present."""
    search_dirs = [Path(colmap_bin).parent, *[Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]]
    required = ("cublasLt64_12.dll", "nvrtc64_120_0.dll", "cudnn64_9.dll")
    for dll in required:
        if not any((d / dll).is_file() for d in search_dirs if d.is_dir()):
            return False
    return True


def _run_colmap(
    args: list[str],
    colmap_bin: str,
    cwd: Path | None = None,
    logger: RunLogger | None = None,
    stage_label: str = StageName.POSE_ESTIMATE.value,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    colmap_dir = str(Path(colmap_bin).parent)
    env["PATH"] = colmap_dir + os.pathsep + env.get("PATH", "")

    cmd = [colmap_bin, *args]
    if logger:
        logger.emit(f"Running: {' '.join(cmd[:4])} ...", stage=stage_label)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise RuntimeError(f"COLMAP command failed ({args[0]}): {tail}")
    return proc


def _stage_selected_images(dataset: ReconstructionDataset, images_dir: Path, max_workers: int = 8) -> dict[str, int]:
    """Stage selected working images into COLMAP input folder via hardlink/copy in parallel."""
    if images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Path, Path, str, int]] = []
    name_to_idx: dict[str, int] = {}
    for idx, frame in enumerate(dataset.frames):
        if frame.split == "unselected":
            continue
        src = Path(frame.working_image_path or frame.source_image_path)
        if not src.is_file():
            raise FileNotFoundError(f"Selected frame image missing: {src}")
        target_name = f"{frame.frame_id}{src.suffix.lower()}"
        dst = images_dir / target_name
        tasks.append((src, dst, target_name, idx))
        name_to_idx[target_name] = idx

    def _link_or_copy(item: tuple[Path, Path, str, int]) -> None:
        src, dst, _, _ = item
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, min(len(tasks), max_workers))) as pool:
            list(pool.map(_link_or_copy, tasks))
    return name_to_idx


def _compute_sfm_cache_key(dataset: ReconstructionDataset, config: PipelineConfig, settings: AppSettings) -> str:
    selected_sigs = [
        f"{f.frame_id}:{f.working_width}x{f.working_height}"
        for f in dataset.frames
        if f.split != "unselected"
    ]
    payload = {
        "frames": selected_sigs,
        "camera_model": config.camera_model,
        "single_camera": config.single_camera,
        "feature_type": config.colmap_feature_type,
        "matcher_type": config.colmap_matcher_type,
        "max_num_features": config.colmap_max_num_features,
        "loop_closure_overlap": config.loop_closure_overlap,
        "guided_matching": config.colmap_guided_matching,
        "vocab_tree": bool(settings.tools.vocab_tree_path),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class ColmapFeatureMatcher(FeatureMatcher):
    name = "colmap"

    def extract_and_match(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> Path:
        colmap_bin = settings.tools.colmap_bin
        if not colmap_bin:
            raise RuntimeError("COLMAP binary not found. Run scripts/setup_tools.py or configure POLYCAM_COLMAP_BIN.")

        db_path = work_dir / "database.db"
        images_dir = work_dir / "images"
        cache_meta_path = work_dir / "sfm_cache_key.json"
        cache_key = _compute_sfm_cache_key(dataset, config, settings)

        if config.reuse_sfm_cache and db_path.is_file() and cache_meta_path.is_file():
            try:
                cached = json.loads(cache_meta_path.read_text(encoding="utf-8"))
                if cached.get("cache_key") == cache_key and db_path.stat().st_size > 0:
                    if on_progress:
                        on_progress("pose_estimate", {"substage": "feature_cache_hit", "database": str(db_path)})
                    return db_path
            except Exception:
                pass

        if db_path.exists():
            db_path.unlink()

        budget = get_cached_resource_budget()
        threads = str(config.cpu_threads or budget.colmap_threads)
        use_gpu = "1" if config.colmap_use_gpu else "0"
        feat_type = config.colmap_feature_type.upper()
        colmap_feat_enum = "ALIKED_N16ROT" if feat_type == "ALIKED" else feat_type
        onnx_gpu_ok = _onnx_cuda_provider_available(colmap_bin)
        extract_use_gpu = "0" if (feat_type == "ALIKED" and not onnx_gpu_ok) else use_gpu

        if on_progress:
            on_progress(
                "pose_estimate",
                {"substage": "feature_extraction", "feature_type": colmap_feat_enum, "threads": threads, "use_gpu": extract_use_gpu},
            )

        extract_args = [
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--ImageReader.camera_model",
            config.camera_model,
            "--ImageReader.single_camera",
            "1" if config.single_camera else "0",
            "--FeatureExtraction.type",
            colmap_feat_enum,
            "--FeatureExtraction.use_gpu",
            extract_use_gpu,
            "--FeatureExtraction.num_threads",
            threads,
        ]
        if extract_use_gpu == "1":
            extract_args.extend(["--FeatureExtraction.gpu_index", "0"])
        if feat_type == "SIFT":
            extract_args.extend(["--SiftExtraction.max_num_features", str(config.colmap_max_num_features)])
        elif feat_type == "ALIKED":
            aliked_max = min(config.colmap_max_num_features, 8192)
            extract_args.extend(["--AlikedExtraction.max_num_features", str(aliked_max)])

        _run_colmap(extract_args, colmap_bin)

        num_selected = sum(1 for f in dataset.frames if f.split != "unselected")
        matcher = config.colmap_matcher_type
        is_onnx_matcher = matcher in ("sift_lightglue", "aliked_lightglue") or feat_type == "ALIKED"
        match_use_gpu = "0" if (is_onnx_matcher and not onnx_gpu_ok) else use_gpu

        if on_progress:
            on_progress(
                "pose_estimate",
                {"substage": "feature_matching", "matcher": matcher, "threads": threads, "use_gpu": match_use_gpu},
            )

        if matcher == "exhaustive" or num_selected <= 35:
            match_cmd = "exhaustive_matcher"
            match_args = [
                match_cmd,
                "--database_path",
                str(db_path),
                "--FeatureMatching.use_gpu",
                match_use_gpu,
                "--FeatureMatching.num_threads",
                threads,
            ]
        elif matcher == "vocab_tree":
            if not settings.tools.vocab_tree_path or not Path(settings.tools.vocab_tree_path).is_file():
                raise RuntimeError(
                    "vocab_tree matching requested, but vocab_tree_path is missing. "
                    "Run `python scripts/setup_tools.py --install-vocab-tree` or select sequential/lightglue."
                )
            # First ensure temporal neighbors are matched sequentially, then augment with vocab-tree loop/cross-view pairs
            seq_args = [
                "sequential_matcher",
                "--database_path",
                str(db_path),
                "--SequentialMatching.overlap",
                str(config.loop_closure_overlap),
                "--SequentialMatching.quadratic_overlap",
                "1",
                "--SequentialMatching.num_threads",
                threads,
                "--FeatureMatching.use_gpu",
                match_use_gpu,
                "--FeatureMatching.num_threads",
                threads,
                "--FeatureMatching.type",
                "ALIKED_BRUTEFORCE" if feat_type == "ALIKED" else "SIFT_BRUTEFORCE",
            ]
            if match_use_gpu == "1":
                seq_args.extend(["--FeatureMatching.gpu_index", "0"])
            _run_colmap(seq_args, colmap_bin)

            match_cmd = "vocab_tree_matcher"
            match_args = [
                match_cmd,
                "--database_path",
                str(db_path),
                "--VocabTreeMatching.vocab_tree_path",
                settings.tools.vocab_tree_path,
                "--VocabTreeMatching.num_images",
                "45",
                "--VocabTreeMatching.num_threads",
                threads,
                "--FeatureMatching.use_gpu",
                match_use_gpu,
                "--FeatureMatching.num_threads",
                threads,
            ]
        else:
            match_cmd = "sequential_matcher"
            match_args = [
                match_cmd,
                "--database_path",
                str(db_path),
                "--SequentialMatching.overlap",
                str(config.loop_closure_overlap),
                "--SequentialMatching.quadratic_overlap",
                "1",
                "--SequentialMatching.num_threads",
                threads,
                "--FeatureMatching.use_gpu",
                match_use_gpu,
                "--FeatureMatching.num_threads",
                threads,
            ]
            if feat_type == "SIFT" and settings.tools.vocab_tree_path and Path(settings.tools.vocab_tree_path).is_file():
                match_args.extend([
                    "--SequentialMatching.loop_detection",
                    "1",
                    "--SequentialMatching.loop_detection_period",
                    "3",
                    "--SequentialMatching.vocab_tree_path",
                    settings.tools.vocab_tree_path,
                ])

        if match_use_gpu == "1":
            match_args.extend(["--FeatureMatching.gpu_index", "0"])
        if config.colmap_guided_matching:
            match_args.extend(["--FeatureMatching.guided_matching", "1"])

        if matcher == "sift_lightglue":
            match_args.extend(["--FeatureMatching.type", "SIFT_LIGHTGLUE"])
        elif matcher == "aliked_lightglue":
            match_args.extend(["--FeatureMatching.type", "ALIKED_LIGHTGLUE"])
        elif feat_type == "ALIKED":
            match_args.extend(["--FeatureMatching.type", "ALIKED_BRUTEFORCE"])
        else:
            match_args.extend(["--FeatureMatching.type", "SIFT_BRUTEFORCE"])

        _run_colmap(match_args, colmap_bin)
        cache_meta_path.write_text(json.dumps({"cache_key": cache_key}, indent=2), encoding="utf-8")
        return db_path


def validate_pose_estimation(
    selected_count: int,
    registered_poses: list[np.ndarray],
    reproj_errors: list[float],
    num_points: int,
    num_components: int,
    config: PipelineConfig,
    registered_mask: list[bool] | None = None,
) -> PoseValidationReport:
    issues: list[ValidationIssue] = []
    registered_count = len(registered_poses)
    reg_ratio = registered_count / max(selected_count, 1)

    mean_err = float(np.mean(reproj_errors)) if reproj_errors else 999.0
    median_err = float(np.median(reproj_errors)) if reproj_errors else 999.0
    traj_stats = compute_trajectory_stats(registered_poses)
    median_baseline = traj_stats["median_step_units"]
    max_jump = traj_stats["max_step_jump_ratio"]
    traj_len = traj_stats["trajectory_length_units"]

    valid = True
    if registered_count < 4:
        valid = False
        issues.append(
            ValidationIssue(
                severity="error",
                code="TOO_FEW_REGISTERED",
                message=f"Only {registered_count} frames registered (minimum 4 required).",
            )
        )
    if reg_ratio < config.min_registered_ratio:
        valid = False
        issues.append(
            ValidationIssue(
                severity="error",
                code="LOW_REGISTRATION_RATIO",
                message=f"Registration ratio {reg_ratio:.1%} is below threshold {config.min_registered_ratio:.1%}.",
            )
        )
    if num_components > 1:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="DISCONNECTED_RECONSTRUCTIONS",
                message=f"COLMAP produced {num_components} disconnected sub-models; using largest component.",
            )
        )
    if num_points < 50:
        valid = False
        issues.append(
            ValidationIssue(
                severity="error",
                code="INSUFFICIENT_SPARSE_POINTS",
                message=f"Sparse reconstruction contains only {num_points} 3D points (minimum 50 required).",
            )
        )
    if registered_count >= 4:
        centers = np.array([p[:3, 3] for p in registered_poses])
        bbox_diag = float(np.linalg.norm(np.max(centers, axis=0) - np.min(centers, axis=0)))
        if bbox_diag < 1e-4 or median_baseline < 1e-5:
            valid = False
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="INSUFFICIENT_PARALLAX",
                    message="Camera centers show near-zero translation baseline (pure rotation or stationary video).",
                )
            )
    if median_err > config.max_reprojection_error_px:
        valid = False
        issues.append(
            ValidationIssue(
                severity="error",
                code="HIGH_REPROJECTION_ERROR",
                message=f"Median reprojection error {median_err:.2f} px exceeds limit {config.max_reprojection_error_px:.2f} px.",
            )
        )
    elif mean_err > config.max_reprojection_error_px * 1.5:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="HIGH_MEAN_REPROJECTION_ERROR",
                message=f"Mean reprojection error {mean_err:.2f} px is elevated (median {median_err:.2f} px).",
            )
        )
    if max_jump > 8.0 and registered_count >= 6:
        issues.append(
            ValidationIssue(
                severity="warning",
                code="TRAJECTORY_JUMP_DETECTED",
                message=f"Max camera step jump is {max_jump:.1f}x median step; potential drift or tracking skip.",
            )
        )
    if registered_mask and len(registered_mask) >= 10:
        max_unreg_run = 0
        cur_run = 0
        for ok in registered_mask:
            if not ok:
                cur_run += 1
                if cur_run > max_unreg_run:
                    max_unreg_run = cur_run
            else:
                cur_run = 0
        gap_ratio = max_unreg_run / float(len(registered_mask))
        if max_unreg_run >= 12 and gap_ratio > 0.35:
            valid = False
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="MISSING_RECORDING_SECTION",
                    message=(
                        f"Missing contiguous recording section: {max_unreg_run}/{len(registered_mask)} "
                        f"({gap_ratio:.1%}) consecutive frames failed to register."
                    ),
                )
            )
        elif max_unreg_run >= 8 and gap_ratio > 0.15:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="TEMPORAL_COVERAGE_GAP",
                    message=(
                        f"Contiguous unregistered gap of {max_unreg_run}/{len(registered_mask)} "
                        f"({gap_ratio:.1%}) selected frames detected."
                    ),
                )
            )

    return PoseValidationReport(
        valid=valid,
        selected_frames=selected_count,
        registered_frames=registered_count,
        registration_ratio=round(reg_ratio, 4),
        num_components=num_components,
        mean_reprojection_error_px=round(mean_err, 4),
        median_reprojection_error_px=round(median_err, 4),
        median_baseline_units=round(median_baseline, 6),
        max_step_jump_ratio=round(max_jump, 3),
        trajectory_length_units=round(traj_len, 4),
        issues=issues,
    )


class ColmapPoseEstimator(PoseEstimator):
    name = "colmap"

    def estimate_poses(
        self,
        dataset: ReconstructionDataset,
        work_dir: Path,
        config: PipelineConfig,
        settings: AppSettings,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[ReconstructionDataset, PoseValidationReport]:
        colmap_bin = settings.tools.colmap_bin
        if not colmap_bin:
            raise RuntimeError("COLMAP binary not found. Run scripts/setup_tools.py or configure POLYCAM_COLMAP_BIN.")

        work_dir.mkdir(parents=True, exist_ok=True)
        images_dir = work_dir / "images"
        sparse_root = work_dir / "sparse"
        if sparse_root.exists():
            shutil.rmtree(sparse_root)
        sparse_root.mkdir(parents=True, exist_ok=True)

        budget = get_cached_resource_budget()
        threads = str(config.cpu_threads or budget.colmap_threads)
        name_to_idx = _stage_selected_images(dataset, images_dir, max_workers=budget.cpu_workers_io)
        selected_count = len(name_to_idx)
        if selected_count < 4:
            raise PoseEstimationError(f"Need at least 4 selected frames for SfM, got {selected_count}")

        matcher = ColmapFeatureMatcher()
        db_path = matcher.extract_and_match(dataset, work_dir, config, settings, on_progress=on_progress)

        if on_progress:
            on_progress("pose_estimate", {"substage": "mapping", "mapper": config.colmap_mapper_type, "threads": threads})

        if config.colmap_mapper_type == "global" or config.pose_backend == "colmap_global":
            global_args = [
                "global_mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(sparse_root),
                "--GlobalMapper.num_threads",
                threads,
            ]
            if config.colmap_use_gpu and config.colmap_ba_use_gpu:
                global_args.extend([
                    "--GlobalMapper.gp_use_gpu",
                    "1",
                    "--GlobalMapper.gp_gpu_index",
                    "0",
                    "--GlobalMapper.ba_ceres_use_gpu",
                    "1",
                    "--GlobalMapper.ba_gpu_index",
                    "0",
                ])
            _run_colmap(global_args, colmap_bin)
        else:
            mapper_args = [
                "mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(sparse_root),
                "--Mapper.num_threads",
                threads,
                "--Mapper.ba_global_max_num_iterations",
                str(config.colmap_ba_global_max_iterations),
            ]
            if config.colmap_use_gpu and config.colmap_ba_use_gpu:
                mapper_args.extend(["--Mapper.ba_use_gpu", "1", "--Mapper.ba_gpu_index", "0"])
            _run_colmap(mapper_args, colmap_bin)

        component_dirs = sorted([d for d in sparse_root.iterdir() if d.is_dir()], key=lambda d: d.name)
        if not component_dirs:
            report = PoseValidationReport(
                valid=False,
                selected_frames=selected_count,
                registered_frames=0,
                registration_ratio=0.0,
                num_components=0,
                mean_reprojection_error_px=999.0,
                median_reprojection_error_px=999.0,
                median_baseline_units=0.0,
                max_step_jump_ratio=1.0,
                trajectory_length_units=0.0,
                issues=[
                    ValidationIssue(
                        severity="error",
                        code="NO_SFM_MODEL",
                        message="COLMAP produced 0 sparse models. Check video parallax, texture, and frame overlap.",
                    )
                ],
            )
            raise PoseEstimationError("COLMAP produced 0 sparse reconstruction models", report=report)

        # Pick largest registered component
        best_model = None
        best_dir = component_dirs[0]
        for comp_dir in component_dirs:
            cams, imgs, pts = load_colmap_model(comp_dir)
            if best_model is None or len(imgs) > len(best_model[1]):
                best_model = (cams, imgs, pts)
                best_dir = comp_dir

        assert best_model is not None
        working_cams, colmap_images, colmap_points = best_model

        # Map working cameras back to source image resolution explicitly
        source_cams = {}
        ref_frame = next((f for f in dataset.frames if f.split != "unselected"), dataset.frames[0])
        for cam_id, w_cam in working_cams.items():
            source_cams[cam_id] = scale_intrinsics(w_cam, ref_frame.width, ref_frame.height)

        registered_c2w: list[np.ndarray] = []
        for frame in dataset.frames:
            frame.pose = CameraPose(registered=False)

        for img_name, c_img in colmap_images.items():
            idx = name_to_idx.get(img_name)
            if idx is None:
                continue
            validate_se3(c_img.world_to_cam)
            validate_se3(c_img.cam_to_world)
            frame = dataset.frames[idx]
            frame.camera_id = c_img.camera_id
            frame.pose = CameraPose(
                registered=True,
                world_to_cam=c_img.world_to_cam.tolist(),
                cam_to_world=c_img.cam_to_world.tolist(),
            )
            registered_c2w.append(c_img.cam_to_world)

        # Order registered camera matrices chronologically for trajectory analysis
        ordered_c2w = [
            np.asarray(f.pose.cam_to_world, dtype=np.float64)
            for f in dataset.frames
            if f.pose and f.pose.registered and f.pose.cam_to_world is not None
        ]

        # Reject extreme spatial outlier poses (e.g. global_mapper translation drift) before training
        if len(ordered_c2w) >= 12:
            centers_all = np.array([m[:3, 3] for m in ordered_c2w])
            med_c = np.median(centers_all, axis=0)
            dists_c = np.linalg.norm(centers_all - med_c, axis=1)
            p75_c = float(np.percentile(dists_c, 75))
            outlier_thresh = max(25.0, p75_c * 5.0)
            outlier_count = 0
            for f in dataset.frames:
                if f.pose and f.pose.registered and f.pose.cam_to_world is not None:
                    pos = np.asarray(f.pose.cam_to_world, dtype=np.float64)[:3, 3]
                    if float(np.linalg.norm(pos - med_c)) > outlier_thresh:
                        f.pose = CameraPose(registered=False)
                        outlier_count += 1
            if outlier_count > 0:
                ordered_c2w = [
                    np.asarray(f.pose.cam_to_world, dtype=np.float64)
                    for f in dataset.frames
                    if f.pose and f.pose.registered and f.pose.cam_to_world is not None
                ]

        reproj_errors = [pt.error for pt in colmap_points]

        registered_mask = [
            bool(f.pose and f.pose.registered)
            for f in dataset.frames
            if f.split != "unselected"
        ]
        report = validate_pose_estimation(
            selected_count=selected_count,
            registered_poses=ordered_c2w,
            reproj_errors=reproj_errors,
            num_points=len(colmap_points),
            num_components=len(component_dirs),
            config=config,
            registered_mask=registered_mask,
        )

        # Export canonical sparse PLY even if validation fails so users can inspect failure diagnostics
        sparse_ply = work_dir / "sparse_points.ply"
        if colmap_points:
            xyz = np.stack([p.xyz for p in colmap_points], axis=0)
            rgb = np.stack([p.rgb for p in colmap_points], axis=0)
        else:
            xyz = np.zeros((0, 3), dtype=np.float32)
            rgb = np.zeros((0, 3), dtype=np.uint8)
        write_ply_xyzrgb(sparse_ply, xyz, rgb)

        # Also convert winning COLMAP model to TXT for easy inspection/interop
        txt_dir = work_dir / "sparse_txt"
        txt_dir.mkdir(parents=True, exist_ok=True)
        _run_colmap(
            ["model_converter", "--input_path", str(best_dir), "--output_path", str(txt_dir), "--output_type", "TXT"],
            colmap_bin,
        )

        dataset.working_cameras = working_cams
        dataset.cameras = source_cams
        if len(xyz) > 0:
            bounds_min = np.min(xyz, axis=0).tolist()
            bounds_max = np.max(xyz, axis=0).tolist()
            centroid = np.median(xyz, axis=0)
        else:
            bounds_min = [0.0, 0.0, 0.0]
            bounds_max = [0.0, 0.0, 0.0]
            centroid = np.zeros(3, dtype=np.float64)

        dataset.sparse_points = SparsePointCloudInfo(
            count=len(colmap_points),
            ply_path=str(sparse_ply.resolve()),
            bounds_min=[float(v) for v in bounds_min],
            bounds_max=[float(v) for v in bounds_max],
            centroid=[float(v) for v in centroid.tolist()],
            mean_reprojection_error_px=report.mean_reprojection_error_px,
            num_components=len(component_dirs),
            registration_ratio=report.registration_ratio,
        )
        dataset.scene_to_viewer_matrix = compute_scene_to_viewer_matrix(ordered_c2w, scene_center=centroid).tolist()

        if not report.valid:
            err_msgs = "; ".join(i.message for i in report.issues if i.severity == "error")
            raise PoseEstimationError(f"Pose estimation failed validation: {err_msgs}", report=report)

        return dataset, report


def get_pose_estimator(name: str) -> PoseEstimator:
    if name in ("colmap", "colmap_global"):
        return ColmapPoseEstimator()
    raise ValueError(
        f"Pose estimator '{name}' is not installed/configured. Available: ['colmap', 'colmap_global']"
    )


def run_pose_and_sparse_stages(
    dataset: ReconstructionDataset,
    sfm_dir: Path,
    config: PipelineConfig,
    settings: AppSettings,
    logger: RunLogger | None = None,
    on_progress: ProgressCallback | None = None,
) -> tuple[ReconstructionDataset, PoseValidationReport, StageResult, StageResult]:
    t0 = time.perf_counter()
    estimator = get_pose_estimator(config.pose_backend)
    dataset, report = estimator.estimate_poses(dataset, sfm_dir, config, settings, on_progress=on_progress)
    dur = time.perf_counter() - t0

    if logger:
        for issue in report.issues:
            logger.emit(
                issue.message,
                level="WARNING" if issue.severity == "warning" else "ERROR",
                stage=StageName.POSE_ESTIMATE.value,
            )
        logger.emit(
            f"COLMAP registered {report.registered_frames}/{report.selected_frames} frames ({report.registration_ratio:.1%}), "
            f"{dataset.sparse_points.count} sparse points, median reproj error {report.median_reprojection_error_px:.2f} px",
            stage=StageName.POSE_ESTIMATE.value,
            data=report.model_dump(),
        )

    pose_stage = StageResult(
        stage=StageName.POSE_ESTIMATE,
        status="completed",
        duration_sec=round(dur * 0.7, 3),
        outputs=report.model_dump(),
        warnings=[i.message for i in report.issues if i.severity == "warning"],
    )
    sparse_stage = StageResult(
        stage=StageName.SPARSE_GEOMETRY,
        status="completed",
        duration_sec=round(dur * 0.3, 3),
        outputs=dataset.sparse_points.model_dump(),
    )
    return dataset, report, pose_stage, sparse_stage
