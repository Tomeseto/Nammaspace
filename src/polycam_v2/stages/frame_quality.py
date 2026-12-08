from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..config.settings import PipelineConfig
from ..core.contracts import FrameQualityMetrics, FrameRecord, StageName, StageResult
from ..core.logging_utils import RunLogger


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


def analyze_frame_quality(
    frames: list[FrameRecord],
    config: PipelineConfig,
    logger: RunLogger | None = None,
) -> tuple[list[FrameRecord], StageResult]:
    """Compute sharpness, motion blur, exposure clipping, duplicate score, and optical flow."""
    t0 = time.perf_counter()
    prev_thumb: np.ndarray | None = None
    prev_gray_flow: np.ndarray | None = None
    prev_pts: np.ndarray | None = None

    orb = cv2.ORB_create(nfeatures=500)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev_des = None

    for frame in frames:
        path = frame.working_image_path or frame.source_image_path
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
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

        sharpness, motion_blur, mean_b, under_pct, over_pct = _compute_blur_and_exposure(img)

        thumb = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        duplicate_score = 0.0
        if prev_thumb is not None:
            l1 = float(np.mean(np.abs(thumb - prev_thumb)))
            duplicate_score = max(0.0, min(1.0, 1.0 - l1 * 4.0))
        prev_thumb = thumb

        # Sparse optical flow & ORB visual overlap vs previous frame
        flow_px = 0.0
        overlap_score = 1.0
        flow_img = cv2.resize(img, (320, max(32, int(320 * img.shape[0] / max(img.shape[1], 1)))), interpolation=cv2.INTER_AREA)
        kp, des = orb.detectAndCompute(flow_img, None)

        if prev_gray_flow is not None and prev_pts is not None and len(prev_pts) >= 12:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray_flow, flow_img, prev_pts, None)
            if next_pts is not None and status is not None:
                good_mask = status.reshape(-1) == 1
                if int(np.sum(good_mask)) >= 5:
                    disp = np.linalg.norm(next_pts[good_mask] - prev_pts[good_mask], axis=-1)
                    flow_px = float(np.median(disp))

        if prev_des is not None and des is not None and len(prev_des) > 0 and len(des) > 0:
            matches = bf.match(prev_des, des)
            good = [m for m in matches if m.distance < 48.0]
            overlap_score = min(1.0, len(good) / max(1.0, min(len(prev_des), len(des)) * 0.45))

        prev_gray_flow = flow_img
        prev_pts = cv2.goodFeaturesToTrack(flow_img, maxCorners=120, qualityLevel=0.01, minDistance=8)
        prev_des = des

        exposure_penalty = max(0.0, 1.0 - (under_pct + over_pct) / 60.0)
        quality_score = motion_blur * exposure_penalty

        accepted = True
        rejection_reason = None
        if sharpness < config.min_sharpness:
            accepted = False
            rejection_reason = f"blurry(laplacian={sharpness:.1f}<{config.min_sharpness:.1f})"
        elif duplicate_score > config.max_duplicate_similarity:
            accepted = False
            rejection_reason = f"near_duplicate(sim={duplicate_score:.3f})"

        frame.quality = FrameQualityMetrics(
            sharpness_laplacian=round(sharpness, 3),
            motion_blur_score=round(motion_blur, 3),
            mean_brightness=round(mean_b, 2),
            underexposed_pct=round(under_pct, 2),
            overexposed_pct=round(over_pct, 2),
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
            f"Quality check complete: {accepted_count}/{len(frames)} frames passed baseline filters",
            stage=StageName.FRAME_QUALITY.value,
            data={"total_frames": len(frames), "accepted_frames": accepted_count},
        )
    return frames, StageResult(
        stage=StageName.FRAME_QUALITY,
        status="completed",
        duration_sec=dur,
        outputs={"total_frames": len(frames), "accepted_frames": accepted_count},
    )
