from __future__ import annotations

import time

import numpy as np

from ..config.settings import PipelineConfig
from ..core.contracts import FrameRecord, StageName, StageResult
from ..core.interfaces import FrameSelector
from ..core.logging_utils import RunLogger


def assign_train_val_splits(selected: list[FrameRecord], heldout_stride: int) -> None:
    """Assign deterministic train/val split keeping endpoints in training."""
    if not selected:
        return
    for i, frame in enumerate(selected):
        if heldout_stride > 0 and len(selected) >= 8 and 0 < i < len(selected) - 1 and (i % heldout_stride == 0):
            frame.split = "val"
        else:
            frame.split = "train"


class UniformFrameSelector(FrameSelector):
    name = "uniform"

    def select(self, frames: list[FrameRecord], config: PipelineConfig) -> list[FrameRecord]:
        for f in frames:
            f.split = "unselected"
        if not frames:
            return []
        target = min(config.max_frames, len(frames))
        indices = np.unique(np.linspace(0, len(frames) - 1, target, dtype=int)).tolist()
        chosen = [frames[i] for i in indices]
        assign_train_val_splits(chosen, config.heldout_stride)
        return chosen


class QualityAwareKeyframeSelector(FrameSelector):
    """Selects sharp, non-duplicate keyframes while preserving overlap and motion coverage."""

    name = "quality_aware"

    def select(self, frames: list[FrameRecord], config: PipelineConfig) -> list[FrameRecord]:
        for f in frames:
            f.split = "unselected"
        if not frames:
            return []

        candidates = [f for f in frames if (f.quality is None or f.quality.accepted)]
        # Fallback if strict threshold rejected too many frames (e.g. dim indoor video)
        if len(candidates) < min(8, len(frames)):
            ranked = sorted(
                frames,
                key=lambda f: f.quality.quality_score if f.quality else 0.0,
                reverse=True,
            )
            keep_ids = {f.frame_id for f in ranked[: max(min(len(frames), config.max_frames), min(8, len(frames)))]}
            candidates = [f for f in frames if f.frame_id in keep_ids]

        target = min(config.max_frames, len(candidates))
        if len(candidates) <= target:
            chosen = list(candidates)
            assign_train_val_splits(chosen, config.heldout_stride)
            return chosen

        # Divide timeline into `target` temporal windows and pick the sharpest/well-exposed frame per window
        # while avoiding near-duplicates and preferring healthy viewpoint motion + visual overlap.
        edges = np.linspace(0, len(candidates), target + 1, dtype=int)
        chosen: list[FrameRecord] = []
        for w_idx in range(target):
            start, end = int(edges[w_idx]), int(edges[w_idx + 1])
            if end <= start:
                continue
            window = candidates[start:end]

            def _score_candidate(f: FrameRecord) -> float:
                q = f.quality
                if q is None:
                    return 0.0
                dup_factor = 1.0 if q.duplicate_score < 0.92 else 0.4
                # Reward viewpoint diversity when moving smoothly without excessive blur; penalize stagnant pauses
                if q.optical_flow_px < 0.8 and q.duplicate_score > 0.85:
                    motion_factor = 0.65
                elif 1.5 <= q.optical_flow_px <= 28.0:
                    motion_factor = 1.1
                else:
                    motion_factor = 1.0
                overlap_factor = 1.05 if q.overlap_score >= 0.3 else 0.85
                return q.quality_score * dup_factor * motion_factor * overlap_factor

            best = max(window, key=_score_candidate)
            if chosen and chosen[-1].frame_id == best.frame_id:
                continue
            chosen.append(best)

        assign_train_val_splits(chosen, config.heldout_stride)
        return chosen


def get_frame_selector(name: str) -> FrameSelector:
    if name == "uniform":
        return UniformFrameSelector()
    if name == "quality_aware":
        return QualityAwareKeyframeSelector()
    raise ValueError(f"Unknown frame selector '{name}'")


def select_keyframes(
    frames: list[FrameRecord],
    config: PipelineConfig,
    logger: RunLogger | None = None,
) -> tuple[list[FrameRecord], StageResult]:
    t0 = time.perf_counter()
    selector = get_frame_selector(config.frame_selector)
    selected = selector.select(frames, config)
    train_count = sum(1 for f in selected if f.split == "train")
    val_count = sum(1 for f in selected if f.split == "val")
    dur = time.perf_counter() - t0
    if logger:
        logger.emit(
            f"Selected {len(selected)} keyframes via '{selector.name}' ({train_count} train, {val_count} val)",
            stage=StageName.KEYFRAME_SELECT.value,
            data={"selected": len(selected), "train": train_count, "val": val_count},
        )
    return selected, StageResult(
        stage=StageName.KEYFRAME_SELECT,
        status="completed",
        duration_sec=dur,
        outputs={"selector": selector.name, "selected": len(selected), "train": train_count, "val": val_count},
    )
