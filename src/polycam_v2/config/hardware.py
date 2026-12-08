"""Hardware capability detection and dynamic workstation resource budgeting."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import os
import platform
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, Field


class HardwareProfile(BaseModel):
    os_name: str
    cpu_name: str
    physical_cores: int
    logical_threads: int
    p_cores: int = 0
    p_threads: int = 0
    e_cores: int = 0
    e_threads: int = 0
    ram_total_gb: float
    ram_available_gb: float
    ram_used_pct: float
    gpu_available: bool = False
    gpu_name: str | None = None
    gpu_driver_version: str | None = None
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    vram_used_gb: float = 0.0
    gpu_temperature_c: float | None = None
    gpu_utilization_pct: float | None = None
    gpu_power_draw_w: float | None = None
    gpu_power_limit_w: float | None = None
    storage_root: str = ""
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0


class ResourceBudget(BaseModel):
    vram_budget_gb: float = Field(ge=1.0)
    ram_budget_gb: float = Field(ge=2.0)
    cpu_workers_io: int = Field(ge=1)
    cpu_workers_compute: int = Field(ge=1)
    colmap_threads: int = Field(ge=1)
    recommended_image_cache_mode: str = "cpu_pinned"
    recommended_preset: str = "balanced"
    max_safe_gaussians: int = 1_500_000
    notes: list[str] = Field(default_factory=list)


def _detect_windows_pe_cores() -> tuple[int, int, int, int]:
    """Return (p_cores, p_threads, e_cores, e_threads) via Win32 GetLogicalProcessorInformationEx."""
    if os.name != "nt":
        return 0, 0, 0, 0
    try:
        kernel32 = ctypes.windll.kernel32
        relation_processor_core = 0
        buf_len = w.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(relation_processor_core, None, ctypes.byref(buf_len))
        if buf_len.value == 0:
            return 0, 0, 0, 0
        buf = (ctypes.c_ubyte * buf_len.value)()
        ok = kernel32.GetLogicalProcessorInformationEx(relation_processor_core, buf, ctypes.byref(buf_len))
        if not ok:
            return 0, 0, 0, 0
        raw = bytes(buf)
        offset = 0
        p_cores = p_threads = e_cores = e_threads = 0
        while offset < buf_len.value:
            size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
            if size <= 0:
                break
            eff_class = raw[offset + 9]
            mask = int.from_bytes(raw[offset + 32 : offset + 40], "little")
            threads = bin(mask).count("1")
            if eff_class == 1:
                p_cores += 1
                p_threads += threads
            else:
                e_cores += 1
                e_threads += threads
            offset += size
        return p_cores, p_threads, e_cores, e_threads
    except Exception:
        return 0, 0, 0, 0


def query_nvidia_gpu() -> dict[str, Any] | None:
    """Query live NVIDIA GPU telemetry via nvidia-smi without initializing a CUDA context."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used,temperature.gpu,utilization.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]

        def _flt(idx: int) -> float | None:
            if idx >= len(parts) or parts[idx] in ("", "N/A", "[N/A]", "[Not Supported]"):
                return None
            try:
                return float(parts[idx])
            except ValueError:
                return None

        mem_total_mb = _flt(2) or 0.0
        mem_free_mb = _flt(3) or 0.0
        mem_used_mb = _flt(4) or 0.0
        return {
            "name": parts[0],
            "driver_version": parts[1] if len(parts) > 1 else None,
            "memory_total_mb": mem_total_mb,
            "memory_free_mb": mem_free_mb,
            "memory_used_mb": mem_used_mb,
            "temperature_c": _flt(5),
            "utilization_pct": _flt(6),
            "power_draw_w": _flt(7),
            "power_limit_w": _flt(8),
        }
    except Exception:
        return None


def detect_hardware_profile(storage_dir: Path | str | None = None) -> HardwareProfile:
    """Inspect live CPU, RAM, GPU, and storage capabilities of the current workstation."""
    vm = psutil.virtual_memory()
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 4
    logical = psutil.cpu_count(logical=True) or physical
    p_cores, p_threads, e_cores, e_threads = _detect_windows_pe_cores()

    target_dir = Path(storage_dir) if storage_dir else Path.cwd()
    if not target_dir.exists():
        target_dir = target_dir.parent if target_dir.parent.exists() else Path.cwd()
    du = shutil.disk_usage(target_dir)

    gpu = query_nvidia_gpu()
    gpu_avail = gpu is not None and (gpu.get("memory_total_mb") or 0.0) > 0.0

    return HardwareProfile(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_name=platform.processor() or "Unknown CPU",
        physical_cores=int(physical),
        logical_threads=int(logical),
        p_cores=p_cores,
        p_threads=p_threads,
        e_cores=e_cores,
        e_threads=e_threads,
        ram_total_gb=round(vm.total / (1024 ** 3), 2),
        ram_available_gb=round(vm.available / (1024 ** 3), 2),
        ram_used_pct=round(float(vm.percent), 1),
        gpu_available=gpu_avail,
        gpu_name=gpu.get("name") if gpu else None,
        gpu_driver_version=gpu.get("driver_version") if gpu else None,
        vram_total_gb=round((gpu["memory_total_mb"] / 1024.0), 2) if gpu else 0.0,
        vram_free_gb=round((gpu["memory_free_mb"] / 1024.0), 2) if gpu else 0.0,
        vram_used_gb=round((gpu["memory_used_mb"] / 1024.0), 2) if gpu else 0.0,
        gpu_temperature_c=gpu.get("temperature_c") if gpu else None,
        gpu_utilization_pct=gpu.get("utilization_pct") if gpu else None,
        gpu_power_draw_w=gpu.get("power_draw_w") if gpu else None,
        gpu_power_limit_w=gpu.get("power_limit_w") if gpu else None,
        storage_root=str(target_dir.resolve()),
        disk_total_gb=round(du.total / (1024 ** 3), 2),
        disk_free_gb=round(du.free / (1024 ** 3), 2),
    )


def compute_resource_budget(profile: HardwareProfile | None = None) -> ResourceBudget:
    """Compute safe working budgets from currently available hardware resources."""
    prof = profile or detect_hardware_profile()
    notes: list[str] = []

    if prof.gpu_available and prof.vram_free_gb > 0:
        # Target ~85% of currently available VRAM while preserving >= 1.5 GB headroom for WDDM/CUDA spikes
        raw_vram = min(prof.vram_free_gb * 0.85, max(1.0, prof.vram_total_gb - 1.5))
        vram_budget = round(max(1.0, raw_vram), 2)
    elif prof.gpu_available and prof.vram_total_gb > 0:
        vram_budget = round(max(1.0, prof.vram_total_gb * 0.82), 2)
    else:
        vram_budget = 4.0
        notes.append("No NVIDIA GPU detected via nvidia-smi; defaulting VRAM budget to 4.0 GB.")

    # Target ~80-82% of currently available RAM, up to 52 GB on 64 GB workstations
    if prof.ram_total_gb >= 48.0:
        ram_budget = round(min(52.0, max(16.0, prof.ram_available_gb * 0.85)), 2)
    else:
        ram_budget = round(max(4.0, prof.ram_available_gb * 0.78), 2)

    logical = max(2, prof.logical_threads)
    if prof.p_threads > 0:
        # Favor P-core threads + half E-cores for heavy compute to avoid hybrid scheduler thrashing
        compute_threads = max(4, min(24, prof.p_threads + max(2, prof.e_cores // 2)))
    else:
        compute_threads = max(2, min(24, logical - 2 if logical > 6 else logical))

    io_workers = max(2, min(16, logical // 2))
    colmap_threads = max(4, min(24, compute_threads))

    if vram_budget >= 16.0:
        cache_mode = "gpu_uint8"
        recommended_preset = "high_quality"
        max_safe_gaussians = 8_000_000
    elif vram_budget >= 10.0:
        cache_mode = "cpu_pinned"
        recommended_preset = "quality"
        max_safe_gaussians = 3_500_000
    else:
        cache_mode = "cpu_pinned" if ram_budget >= 12.0 else "disk"
        recommended_preset = "balanced"
        max_safe_gaussians = 1_400_000

    if prof.disk_free_gb < 25.0:
        notes.append(
            f"Low free disk space ({prof.disk_free_gb:.1f} GB) at {prof.storage_root}; "
            "long high-fidelity runs may require moving storage_dir to a larger volume."
        )

    return ResourceBudget(
        vram_budget_gb=vram_budget,
        ram_budget_gb=ram_budget,
        cpu_workers_io=io_workers,
        cpu_workers_compute=compute_threads,
        colmap_threads=colmap_threads,
        recommended_image_cache_mode=cache_mode,
        recommended_preset=recommended_preset,
        max_safe_gaussians=max_safe_gaussians,
        notes=notes,
    )


@lru_cache(maxsize=1)
def get_cached_resource_budget() -> ResourceBudget:
    return compute_resource_budget(detect_hardware_profile())


def default_vram_limit_gb() -> float:
    return get_cached_resource_budget().vram_budget_gb


def collect_system_telemetry(storage_dir: Path | str | None = None) -> dict[str, Any]:
    """Return lightweight live system telemetry for API health & run monitoring."""
    prof = detect_hardware_profile(storage_dir)
    budget = compute_resource_budget(prof)
    cpu_pct = psutil.cpu_percent(interval=None)
    return {
        "cpu_pct": round(float(cpu_pct), 1),
        "cpu_cores": prof.physical_cores,
        "cpu_threads": prof.logical_threads,
        "p_cores": prof.p_cores,
        "e_cores": prof.e_cores,
        "ram_used_gb": round(prof.ram_total_gb - prof.ram_available_gb, 2),
        "ram_available_gb": prof.ram_available_gb,
        "ram_total_gb": prof.ram_total_gb,
        "ram_used_pct": prof.ram_used_pct,
        "disk_free_gb": prof.disk_free_gb,
        "disk_total_gb": prof.disk_total_gb,
        "budget": budget.model_dump(),
        "gpu": (
            {
                "name": prof.gpu_name,
                "driver_version": prof.gpu_driver_version,
                "memory_used_mb": round(prof.vram_used_gb * 1024.0, 1),
                "memory_free_mb": round(prof.vram_free_gb * 1024.0, 1),
                "memory_total_mb": round(prof.vram_total_gb * 1024.0, 1),
                "temperature_c": prof.gpu_temperature_c,
                "utilization_pct": prof.gpu_utilization_pct,
                "power_draw_w": prof.gpu_power_draw_w,
                "power_limit_w": prof.gpu_power_limit_w,
            }
            if prof.gpu_available
            else None
        ),
    }
