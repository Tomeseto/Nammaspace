from __future__ import annotations

import numpy as np

from ..config.settings import PipelineConfig
from ..core.contracts import ReconstructionDataset, SpatialBlockSpec
from ..core.interfaces import ScenePartitioner


class SingleBlockPartitioner(ScenePartitioner):
    """Single-block partitioner for baseline single-room reconstructions."""

    name = "single_block"

    def partition(self, dataset: ReconstructionDataset, config: PipelineConfig) -> list[SpatialBlockSpec]:
        registered_ids = [f.frame_id for f in dataset.frames if f.pose and f.pose.registered]
        return [
            SpatialBlockSpec(
                block_id="block_000",
                bounds_min=list(dataset.sparse_points.bounds_min),
                bounds_max=list(dataset.sparse_points.bounds_max),
                overlap_margin=config.spatial_block_overlap,
                frame_ids=registered_ids,
            )
        ]


class SpatialGridPartitioner(ScenePartitioner):
    """Overlapping XZ spatial grid partitioner for future multi-room / building reconstruction."""

    name = "spatial_grid"

    def partition(self, dataset: ReconstructionDataset, config: PipelineConfig) -> list[SpatialBlockSpec]:
        block_size = config.spatial_block_size
        if not block_size or block_size <= 0:
            return SingleBlockPartitioner().partition(dataset, config)

        registered = [f for f in dataset.frames if f.pose and f.pose.registered and f.pose.cam_to_world is not None]
        if not registered:
            return SingleBlockPartitioner().partition(dataset, config)

        positions = np.array([np.asarray(f.pose.cam_to_world)[:3, 3] for f in registered])
        bmin = np.min(positions, axis=0)
        bmax = np.max(positions, axis=0)
        margin = float(config.spatial_block_overlap)

        nx = max(1, int(np.ceil((bmax[0] - bmin[0]) / block_size)))
        nz = max(1, int(np.ceil((bmax[2] - bmin[2]) / block_size)))

        blocks: list[SpatialBlockSpec] = []
        for ix in range(nx):
            for iz in range(nz):
                x0 = float(bmin[0] + ix * block_size)
                x1 = float(x0 + block_size)
                z0 = float(bmin[2] + iz * block_size)
                z1 = float(z0 + block_size)
                in_block = [
                    f.frame_id
                    for f, pos in zip(registered, positions)
                    if (x0 - margin <= pos[0] <= x1 + margin) and (z0 - margin <= pos[2] <= z1 + margin)
                ]
                if not in_block:
                    continue
                blocks.append(
                    SpatialBlockSpec(
                        block_id=f"block_{ix:02d}_{iz:02d}",
                        bounds_min=[x0 - margin, float(dataset.sparse_points.bounds_min[1]), z0 - margin],
                        bounds_max=[x1 + margin, float(dataset.sparse_points.bounds_max[1]), z1 + margin],
                        overlap_margin=margin,
                        frame_ids=in_block,
                    )
                )
        return blocks or SingleBlockPartitioner().partition(dataset, config)


def get_scene_partitioner(config: PipelineConfig) -> ScenePartitioner:
    if config.spatial_block_size and config.spatial_block_size > 0:
        return SpatialGridPartitioner()
    return SingleBlockPartitioner()
