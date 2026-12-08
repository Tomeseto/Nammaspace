from __future__ import annotations

import json
from pathlib import Path

from ..core.contracts import ReconstructionDataset, ScaleCalibration


def calibrate_dataset_scale(
    run_dir: Path,
    export_dir: Path | None,
    reference_distance_m: float,
    measured_distance_units: float,
) -> ScaleCalibration:
    """Calibrate monocular scene scale from a user-measured physical reference distance."""
    if reference_distance_m <= 0 or measured_distance_units <= 0:
        raise ValueError("Reference and measured distances must both be positive")

    ds_path = run_dir / "dataset.json"
    if not ds_path.is_file():
        raise FileNotFoundError(f"dataset.json not found in {run_dir}")

    dataset = ReconstructionDataset.model_validate_json(ds_path.read_text(encoding="utf-8"))
    factor = float(reference_distance_m / measured_distance_units)
    cal = ScaleCalibration(
        is_metric=True,
        scale_factor=round(factor, 6),
        method="known_reference_distance",
        reference_distance_m=reference_distance_m,
        measured_distance_units=measured_distance_units,
        note="Calibrated via user-supplied reference distance; accuracy depends on reference placement.",
    )
    dataset.scale_calibration = cal
    ds_path.write_text(dataset.model_dump_json(indent=2), encoding="utf-8")

    if export_dir:
        vm_path = export_dir / "viewer_manifest.json"
        if vm_path.is_file():
            vm = json.loads(vm_path.read_text(encoding="utf-8"))
            vm["scale_calibration"] = cal.model_dump()
            vm_path.write_text(json.dumps(vm, indent=2), encoding="utf-8")
    return cal
