from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..config.hardware import get_cached_resource_budget
from ..config.settings import PipelineConfig
from ..core.contracts import FrameQualityMetrics, FrameRecord, StageName, StageResult
from ..core.logging_utils import RunLogger


@dataclass
class _PerFrameFeatures:
    valid: bool
    sharpness: float = 0.0
    motion_blur: float = 0.0
    mean_b: float = 0.0
    under_pct: float = 100.0
    over_pct: float = 0.0
    thumb: np.ndarray | None = None
    flow_img: np.ndarray | None = None
    pts: np.ndarray | None = None
    des: np.ndarray | None = None


def _compute_blur_and_exposure(gray: np.ndarray) -> tuple[float, float, float, float, float]:
    # Resize to standard width for scale-invariant Laplacian variance comparison
    h, w = gray.shape[:2]
    if max(w, h) > 640:
        scale = 640.0 / max(w, h)
        small = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = gray

    lap = cv2.Laplacian(small, cv2.CV_64F)
    sharpness = float(lap.var())

    gx = cv2.Sobel(small, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_64F, 0, 1, ksize=3)
    ex = float(np.mean(np.abs(gx)))
    ey = float(np.mean(np.abs(gy)))
    anisotropy = min(ex, ey) / max(ex, ey, 1e-6)
    motion_blur_score = sharpness * (0.5 + 0.5 * anisotropy)

    mean_brightness = float(np.mean(small))
    total = float(small.size)
    underexposed_pct = float(np.sum(small < 15) / total * 100.0)
    overexposed_pct = float(np.sum(small > 245) / total * 100.0)
    return sharpness, motion_blur_score, mean_brightness, underexposed_pct, overexposed_pct


def _extract_single_frame_features(frame: FrameRecord) -> _PerFrameFeatures:
    path = frame.working_image_path or frame.source_image_path
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return _PerFrameFeatures(valid=False)

    sharpness, motion_blur, mean_b, under_pct, over_pct = _compute_blur_and_exposure(img)
    thumb = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    flow_h = max(32, int(320 * img.shape[0] / max(img.shape[1], 1)))
    flow_img = cv2.resize(img, (320, flow_h), interpolation=cv2.INTER_AREA)

    # Create local ORB instance per call so thread pool execution is thread-safe
    orb = cv2.ORB_create(nfeatures=500)
    _, des = orb.detectAndCompute(flow_img, None)
    pts = cv2.goodFeaturesToTrack(flow_img, maxCorners=120, qualityLevel=0.01, minDistance=8)

    return _PerFrameFeatures(
        valid=True,
        sharpness=sharpness,
        motion_blur=motion_blur,
        mean_b=mean_b,
        under_pct=under_pct,
        over_pct=over_pct,
        thumb=thumb,
        flow_img=flow_img,
        pts=pts,
        des=des,
    )


def _compute_pair_motion(pair: tuple[_PerFrameFeatures | None, _PerFrameFeatures]) -> tuple[float, float, float]:
    prev_f, cur_f = pair
    if prev_f is None or not prev_f.valid or not cur_f.valid:
        return 0.0, 0.0, 1.0

    duplicate_score = 0.0
    if prev_f.thumb is not None and cur_f.thumb is not None:
        l1 = float(np.mean(np.abs(cur_f.thumb - prev_f.thumb)))
        duplicate_score = max(0.0, min(1.0, 1.0 - l1 * 4.0))

    flow_px = 0.0
    if (
        prev_f.flow_img is not None
        and cur_f.flow_img is not None
        and prev_f.pts is not None
        and len(prev_f.pts) >= 12
    ):
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_f.flow_img, cur_f.flow_img, prev_f.pts, None)
        if next_pts is not None and status is not None:
            good_mask = status.reshape(-1) == 1
            if int(np.sum(good_mask)) >= 5:
                disp = np.linalg.norm(next_pts[good_mask] - prev_f.pts[good_mask], axis=-1)
                flow_px = float(np.median(disp))

    overlap_score = 1.0
    if prev_f.des is not None and cur_f.des is not None and len(prev_f.des) > 0 and len(cur_f.des) > 0:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(prev_f.des, cur_f.des)
        good = [m for m in matches if m.distance < 48.0]
        overlap_score = min(1.0, len(good) / max(1.0, min(len(prev_f.des), len(cur_f.des)) * 0.45))

    return duplicate_score, flow_px, overlap_score


def analyze_frame_quality(
    frames: list[FrameRecord],
    config: PipelineConfig,
    logger: RunLogger | None = None,
) -> tuple[list[FrameRecord], StageResult]:
    """Compute sharpness, motion blur, exposure clipping, duplicate score, and optical flow in parallel."""
    t0 = time.perf_counter()
    if not frames:
        return frames, StageResult(
            stage=StageName.FRAME_QUALITY,
            status="completed",
            duration_sec=0.0,
            outputs={"total_frames": 0, "accepted_frames": 0},
        )

    budget = get_cached_resource_budget()
    workers = max(1, min(len(frames), config.cpu_threads or budget.cpu_workers_compute))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        feats = list(pool.map(_extract_single_frame_features, frames))

        # Build pairwise inputs against most recent valid previous frame (matches sequential behavior)
        pairs: list[tuple[_PerFrameFeatures | None, _PerFrameFeatures]] = []
        last_valid: _PerFrameFeatures | None = None
        for f in feats:
            pairs.append((last_valid, f))
            if f.valid:
                last_valid = f
        pair_metrics = list(pool.map(_compute_pair_motion, pairs))

    for frame, feat, (duplicate_score, flow_px, overlap_score) in zip(frames, feats, pair_metrics):
        if not feat.valid:
            frame.quality = FrameQualityMetrics(
                sharpness_laplacian=0.0,
                motion_blur_score=0.0,
                mean_brightness=0.0,
                underexposed_pct=100.0,
                overexposed_pct=0.0,
                accepted=False,
                rejection_reason="unreadable_image",
            )
            continue

        exposure_penalty = max(0.0, 1.0 - (feat.under_pct + feat.over_pct) / 60.0)
        quality_score = feat.motion_blur * exposure_penalty

        accepted = True
        rejection_reason = None
        if feat.sharpness < config.min_sharpness:
            accepted = False
            rejection_reason = f"blurry(laplacian={feat.sharpness:.1f}<{config.min_sharpness:.1f})"
        elif duplicate_score > config.max_duplicate_similarity:
            accepted = False
            rejection_reason = f"near_duplicate(sim={duplicate_score:.3f})"

        frame.quality = FrameQualityMetrics(
            sharpness_laplacian=round(feat.sharpness, 3),
            motion_blur_score=round(feat.motion_blur, 3),
            mean_brightness=round(feat.mean_b, 2),
            underexposed_pct=round(feat.under_pct, 2),
            overexposed_pct=round(feat.over_pct, 2),
            duplicate_score=round(duplicate_score, 4),
            overlap_score=round(overlap_score, 4),
            optical_flow_px=round(flow_px, 3),
            quality_score=round(quality_score, 3),
            accepted=accepted,
            rejection_reason=rejection_reason,
        )

    accepted_count = sum(1 for f in frames if f.quality and f.quality.accepted)
    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Quality check complete ({workers} threads, {dur:.2f}s): {accepted_count}/{len(frames)} frames passed baseline filters",
            stage=StageName.FRAME_QUALITY.value,
            data={"total_frames": len(frames), "accepted_frames": accepted_count, "workers": workers},
        )
    return frames, StageResult(
        stage=StageName.FRAME_QUALITY,
        status="completed",
        duration_sec=dur,
        outputs={"total_frames": len(frames), "accepted_frames": accepted_count, "workers": workers},
    )
