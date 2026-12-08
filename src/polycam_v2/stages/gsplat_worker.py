"""Isolated Python 3.10 CUDA worker for gsplat 1.5.3 Gaussian Splatting training & held-out evaluation.

Executed by GsplatTrainer via subprocess using JSON configuration and JSON-lines stdout IPC.
Supports DefaultStrategy, AbsGS (absgrad=True), Mip-Splatting (antialiased=True), MCMCStrategy,
3-tier image caching (gpu_uint8 / cpu_pinned / disk), TF32, progressive training resolution,
checkpoint save/resume, VRAM monitoring, OOM recovery, and held-out PSNR/SSIM/LPIPS evaluation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData
from scipy.spatial import cKDTree

import gsplat
from gsplat.exporter import export_splats
from gsplat.strategy import DefaultStrategy, MCMCStrategy


def emit(event_type: str, **payload: object) -> None:
    print(json.dumps({"event": event_type, **payload}), flush=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rgb_to_sh0(rgb: np.ndarray) -> np.ndarray:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device: torch.device | None = None) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    window_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(3, 1, window_size, window_size).contiguous()


def ssim_score(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Compute SSIM on BCHW tensors in [0, 1]."""
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=3) - mu12

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    num = (2.0 * mu12 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return (num / torch.clamp(den, min=1e-8)).mean()


def psnr_score(img1: torch.Tensor, img2: torch.Tensor) -> float:
    mse = float(F.mse_loss(img1, img2).item())
    if mse <= 1e-10:
        return 60.0
    return float(-10.0 * math.log10(mse))


def load_init_ply(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.column_stack(
        [np.asarray(v["x"], dtype=np.float32), np.asarray(v["y"], dtype=np.float32), np.asarray(v["z"], dtype=np.float32)]
    )
    if "red" in v.data.dtype.names:
        rgb = np.column_stack([np.asarray(v["red"]), np.asarray(v["green"]), np.asarray(v["blue"])]).astype(np.float32) / 255.0
    else:
        rgb = np.full((len(xyz), 3), 0.5, dtype=np.float32)
    return xyz, rgb


def compute_initial_scales(xyz: np.ndarray) -> np.ndarray:
    n = len(xyz)
    if n < 4:
        return np.full((n, 3), math.log(0.05), dtype=np.float32)
    tree = cKDTree(xyz)
    dists, _ = tree.query(xyz, k=min(4, n))
    mean_d2 = np.mean(np.square(dists[:, 1:]), axis=1)
    radii = np.sqrt(np.clip(mean_d2, 1e-7, 1.0))
    log_scales = np.log(radii).astype(np.float32)
    return np.repeat(log_scales[:, None], 3, axis=1)


def _decode_view_u8(item: dict) -> tuple[dict, np.ndarray]:
    with Image.open(item["image_path"]) as im:
        rgb_im = im.convert("RGB")
        arr = np.asarray(rgb_im, dtype=np.uint8)
    return item, np.ascontiguousarray(arr)


def load_views(
    views_cfg: list[dict],
    device: torch.device,
    cache_mode: str = "auto",
    ram_budget_gb: float = 32.0,
    io_workers: int = 8,
) -> tuple[list[dict], str]:
    """Load views with 3-tier uint8 caching: gpu_uint8, cpu_pinned, or disk."""
    if not views_cfg:
        return [], "disk"

    est_bytes = sum(int(v["width"]) * int(v["height"]) * 3 for v in views_cfg)
    free_vram, _ = torch.cuda.mem_get_info(device)
    ram_budget_bytes = max(2.0, ram_budget_gb) * (1024.0 ** 3)

    resolved_mode = cache_mode
    if resolved_mode == "auto":
        # Keep uint8 image cache <= 28% of free VRAM (max 6 GB) for gpu_uint8; else cpu_pinned
        if est_bytes <= min(free_vram * 0.28, 6.0 * (1024.0 ** 3)):
            resolved_mode = "gpu_uint8"
        elif est_bytes <= ram_budget_bytes * 0.65:
            resolved_mode = "cpu_pinned"
        else:
            resolved_mode = "disk"

    views: list[dict] = []
    if resolved_mode == "disk":
        for item in views_cfg:
            viewmat = torch.tensor(item["world_to_cam"], dtype=torch.float32, device=device).unsqueeze(0)
            K = torch.tensor(
                [[item["fx"], 0.0, item["cx"]], [0.0, item["fy"], item["cy"]], [0.0, 0.0, 1.0]],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0)
            views.append(
                {
                    "frame_id": item["frame_id"],
                    "image_path": item["image_path"],
                    "width": int(item["width"]),
                    "height": int(item["height"]),
                    "fx": float(item["fx"]),
                    "fy": float(item["fy"]),
                    "cx": float(item["cx"]),
                    "cy": float(item["cy"]),
                    "viewmat": viewmat,
                    "K": K,
                    "cache_mode": "disk",
                }
            )
        return views, "disk"

    with ThreadPoolExecutor(max_workers=max(1, min(len(views_cfg), io_workers))) as pool:
        decoded = list(pool.map(_decode_view_u8, views_cfg))

    for item, arr in decoded:
        h, w = arr.shape[:2]
        t_u8 = torch.from_numpy(arr)
        if resolved_mode == "gpu_uint8":
            img_u8 = t_u8.to(device=device)
        else:
            img_u8 = t_u8.pin_memory()
        viewmat = torch.tensor(item["world_to_cam"], dtype=torch.float32, device=device).unsqueeze(0)
        K = torch.tensor(
            [[item["fx"], 0.0, item["cx"]], [0.0, item["fy"], item["cy"]], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        views.append(
            {
                "frame_id": item["frame_id"],
                "image_path": item["image_path"],
                "image_u8": img_u8,
                "width": int(w),
                "height": int(h),
                "fx": float(item["fx"]),
                "fy": float(item["fy"]),
                "cx": float(item["cx"]),
                "cy": float(item["cy"]),
                "viewmat": viewmat,
                "K": K,
                "cache_mode": resolved_mode,
            }
        )
    return views, resolved_mode


def _fetch_view_float_gpu(view: dict, device: torch.device) -> torch.Tensor:
    mode = view.get("cache_mode", "disk")
    if mode == "gpu_uint8":
        return view["image_u8"].to(dtype=torch.float32).mul_(1.0 / 255.0)
    if mode == "cpu_pinned":
        return view["image_u8"].to(device=device, non_blocking=True).to(dtype=torch.float32).mul_(1.0 / 255.0)
    with Image.open(view["image_path"]) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device)


def _apply_resolution_scale(
    gt: torch.Tensor,
    view: dict,
    scale_factor: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Downsample GT image and scale camera intrinsics identically for progressive resolution training."""
    w, h = view["width"], view["height"]
    if scale_factor >= 0.999:
        return gt, view["K"], w, h
    tw = max(16, int(round(w * scale_factor)) & ~1)
    th = max(16, int(round(h * scale_factor)) & ~1)
    if tw >= w and th >= h:
        return gt, view["K"], w, h

    sx = tw / float(w)
    sy = th / float(h)
    gt_bchw = gt.permute(2, 0, 1).unsqueeze(0)
    gt_scaled = F.interpolate(gt_bchw, size=(th, tw), mode="area").squeeze(0).permute(1, 2, 0).contiguous()
    K_scaled = torch.tensor(
        [[view["fx"] * sx, 0.0, view["cx"] * sx], [0.0, view["fy"] * sy, view["cy"] * sy], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)
    return gt_scaled, K_scaled, tw, th


def compute_scene_scale(views: list[dict]) -> float:
    centers = []
    for v in views:
        vm = v["viewmat"][0].detach().cpu().numpy()
        R = vm[:3, :3]
        t = vm[:3, 3]
        centers.append(-R.T @ t)
    if len(centers) < 2:
        return 1.0
    c = np.stack(centers, axis=0)
    center = np.median(c, axis=0)
    dist = np.linalg.norm(c - center, axis=1)
    # Use 90th percentile so a few SfM outlier cameras cannot blow up means_lr
    return max(0.25, float(np.percentile(dist, 90) * 1.1))


def create_params_and_optimizers(
    xyz: np.ndarray,
    rgb: np.ndarray,
    scales_np: np.ndarray,
    sh_degree: int,
    scene_scale: float,
    device: torch.device,
) -> tuple[torch.nn.ParameterDict, dict[str, torch.optim.Optimizer]]:
    n = len(xyz)
    sh_rest_count = (sh_degree + 1) ** 2 - 1

    means = torch.nn.Parameter(torch.from_numpy(xyz).to(device=device, dtype=torch.float32))
    scales = torch.nn.Parameter(torch.from_numpy(scales_np).to(device=device, dtype=torch.float32))
    quats = torch.nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(n, 1))
    opacities = torch.nn.Parameter(torch.logit(torch.full((n,), 0.1, device=device, dtype=torch.float32)))
    sh0 = torch.nn.Parameter(torch.from_numpy(rgb_to_sh0(rgb)).to(device=device, dtype=torch.float32).unsqueeze(1))
    shN = torch.nn.Parameter(torch.zeros((n, sh_rest_count, 3), device=device, dtype=torch.float32))

    params = torch.nn.ParameterDict(
        {
            "means": means,
            "scales": scales,
            "quats": quats,
            "opacities": opacities,
            "sh0": sh0,
            "shN": shN,
        }
    )

    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    optimizers = {
        k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15)
        for k in ("means", "scales", "quats", "opacities", "sh0", "shN")
    }
    return params, optimizers


def save_checkpoint(
    ckpt_path: Path,
    step: int,
    params: torch.nn.ParameterDict,
    optimizers: dict[str, torch.optim.Optimizer],
    strategy_state: dict,
    history: list[dict],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    payload = {
        "step": step,
        "params": {k: v.detach().cpu() for k, v in params.items()},
        "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
        "history": history,
    }
    torch.save(payload, tmp)
    os.replace(tmp, ckpt_path)


def export_model_formats(
    params: torch.nn.ParameterDict,
    raw_ply: Path,
    compressed_ply: Path | None = None,
) -> None:
    raw_ply.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = raw_ply.with_suffix(".ply.tmp")
    with torch.no_grad():
        export_splats(
            means=params["means"].detach(),
            scales=params["scales"].detach(),
            quats=params["quats"].detach(),
            opacities=params["opacities"].detach(),
            sh0=params["sh0"].detach(),
            shN=params["shN"].detach(),
            format="ply",
            save_to=str(tmp_raw),
        )
    os.replace(tmp_raw, raw_ply)

    if compressed_ply is not None:
        tmp_comp = compressed_ply.with_suffix(".ply.tmp")
        with torch.no_grad():
            export_splats(
                means=params["means"].detach(),
                scales=params["scales"].detach(),
                quats=params["quats"].detach(),
                opacities=params["opacities"].detach(),
                sh0=params["sh0"].detach(),
                shN=params["shN"].detach(),
                format="ply_compressed",
                save_to=str(tmp_comp),
            )
        os.replace(tmp_comp, compressed_ply)


@torch.no_grad()
def evaluate_views(
    params: torch.nn.ParameterDict,
    views: list[dict],
    sh_degree: int,
    antialiased: bool,
    renders_dir: Path,
    device: torch.device,
) -> dict:
    renders_dir.mkdir(parents=True, exist_ok=True)
    window = _gaussian_window(device=device)
    raster_mode = "antialiased" if antialiased else "classic"

    lpips_fn = None
    try:
        import lpips  # type: ignore

        lpips_fn = lpips.LPIPS(net="alex").to(device)
        lpips_fn.eval()
    except Exception:
        lpips_fn = None

    psnrs: list[float] = []
    ssims: list[float] = []
    lpips_vals: list[float] = []
    rendered_items: list[dict] = []

    means = params["means"]
    quats = params["quats"]
    scales = torch.exp(params["scales"])
    opacities = torch.sigmoid(params["opacities"])
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)

    for idx, view in enumerate(views):
        gt = _fetch_view_float_gpu(view, device)
        renders, _, _ = gsplat.rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=view["viewmat"],
            Ks=view["K"],
            width=view["width"],
            height=view["height"],
            sh_degree=sh_degree,
            packed=True,
            rasterize_mode=raster_mode,
        )
        pred = torch.clamp(renders[0], 0.0, 1.0)
        pred_bchw = pred.permute(2, 0, 1).unsqueeze(0).contiguous()
        gt_bchw = gt.permute(2, 0, 1).unsqueeze(0).contiguous()

        p_val = psnr_score(pred_bchw, gt_bchw)
        s_val = float(ssim_score(pred_bchw, gt_bchw, window).item())
        psnrs.append(p_val)
        ssims.append(s_val)

        lp_val = None
        if lpips_fn is not None:
            lp_val = float(lpips_fn(pred_bchw * 2.0 - 1.0, gt_bchw * 2.0 - 1.0).item())
            lpips_vals.append(lp_val)

        out_png = renders_dir / f"eval_{idx:03d}_{view['frame_id']}.png"
        pred_uint8 = (pred.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(pred_uint8).save(out_png)
        rendered_items.append(
            {
                "frame_id": view["frame_id"],
                "render_path": str(out_png),
                "psnr": round(p_val, 4),
                "ssim": round(s_val, 4),
                "lpips": round(lp_val, 4) if lp_val is not None else None,
            }
        )

    opac_vals = opacities.detach().cpu().numpy()
    scales_vals = scales.detach().cpu().numpy()
    max_axis = np.max(scales_vals, axis=1)
    min_axis = np.maximum(np.min(scales_vals, axis=1), 1e-8)
    elongation = max_axis / min_axis

    return {
        "num_eval_views": len(views),
        "psnr_mean": round(float(np.mean(psnrs)), 4) if psnrs else None,
        "ssim_mean": round(float(np.mean(ssims)), 4) if ssims else None,
        "lpips_mean": round(float(np.mean(lpips_vals)), 4) if lpips_vals else None,
        "lpips_available": lpips_fn is not None,
        "low_opacity_floater_pct": round(float(np.mean(opac_vals < 0.02) * 100.0), 3),
        "high_opacity_pct": round(float(np.mean(opac_vals > 0.9) * 100.0), 3),
        "scale_outlier_pct": round(float(np.mean(elongation > 20.0) * 100.0), 3),
        "rendered_views": rendered_items,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Polycam V2 gsplat CUDA worker")
    parser.add_argument("--config", required=True, help="Path to worker JSON config")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg.get("seed", 42)))

    if not torch.cuda.is_available():
        emit("error", message="CUDA is not available in splat-env PyTorch runtime.")
        return 2

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    enable_tf32 = bool(cfg.get("enable_tf32", True))
    if enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    cache_mode = str(cfg.get("image_cache_mode", "auto"))
    ram_budget_gb = float(cfg.get("ram_budget_gb", 32.0))
    io_workers = int(cfg.get("io_workers", 8))

    train_views, active_cache_mode = load_views(
        cfg["train_views"], device, cache_mode=cache_mode, ram_budget_gb=ram_budget_gb, io_workers=io_workers
    )
    # Keep val_views in CPU pinned or disk so they don't occupy training VRAM
    val_cache_pref = "cpu_pinned" if active_cache_mode in ("gpu_uint8", "cpu_pinned") else "disk"
    val_views, _ = load_views(
        cfg.get("val_views", []), device, cache_mode=val_cache_pref, ram_budget_gb=ram_budget_gb, io_workers=io_workers
    )
    if not train_views:
        emit("error", message="No training views provided to gsplat worker.")
        return 2

    xyz, rgb = load_init_ply(Path(cfg["init_ply"]))
    if len(xyz) == 0:
        emit("error", message="Initial sparse point cloud is empty.")
        return 2

    scales_np = compute_initial_scales(xyz)
    scene_scale = compute_scene_scale(train_views)
    sh_degree = int(cfg.get("sh_degree", 1))
    iterations = int(cfg.get("iterations", 7000))
    max_gaussians = int(cfg.get("max_gaussians", 900000))
    strategy_name = cfg.get("strategy", "default")
    absgrad = bool(cfg.get("absgrad", False))
    antialiased = bool(cfg.get("antialiased", True))
    packed = bool(cfg.get("packed", True))
    progressive_res = bool(cfg.get("progressive_resolution", False))
    progressive_sched = [float(s) for s in cfg.get("progressive_schedule", [0.5, 0.75, 1.0]) if float(s) > 0]
    if not progressive_sched:
        progressive_sched = [1.0]
    checkpoint_every = int(cfg.get("checkpoint_every", 1000))
    keep_last_checkpoints = max(1, int(cfg.get("keep_last_checkpoints", 3)))
    cleanup_intermediates = bool(cfg.get("cleanup_intermediates", False))
    vram_limit_mb = float(cfg.get("vram_limit_gb", 5.4)) * 1024.0
    _, total_vram_bytes = torch.cuda.mem_get_info(device)
    vram_total_mb = round(total_vram_bytes / (1024.0 * 1024.0), 1)
    output_dir = Path(cfg["output_dir"])
    ckpt_dir = Path(cfg["checkpoints_dir"])
    cancel_file = Path(cfg["cancel_file"]) if cfg.get("cancel_file") else None
    resume_ckpt = Path(cfg["resume_checkpoint"]) if cfg.get("resume_checkpoint") else None

    params, optimizers = create_params_and_optimizers(xyz, rgb, scales_np, sh_degree, scene_scale, device)

    start_step = 0
    history: list[dict] = []
    fallbacks: list[str] = []
    resumed_path: str | None = None
    if resume_ckpt and resume_ckpt.is_file():
        ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
        start_step = int(ckpt["step"])
        with torch.no_grad():
            for k, tensor in ckpt["params"].items():
                params[k] = torch.nn.Parameter(tensor.to(device=device, dtype=torch.float32))
        lrs = {k: optimizers[k].param_groups[0]["lr"] for k in optimizers}
        optimizers = {
            k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15)
            for k in params
        }
        for k, opt_state in ckpt["optimizers"].items():
            if k in optimizers:
                try:
                    optimizers[k].load_state_dict(opt_state)
                except Exception:
                    pass
        history = list(ckpt.get("history", []))
        resumed_path = str(resume_ckpt)
        emit("log", message=f"Resumed checkpoint at iteration {start_step}/{iterations} ({len(params['means'])} splats)")

    refine_stop = min(max(100, int(iterations * 0.72)), 45000)
    if strategy_name == "mcmc":
        strategy = MCMCStrategy(
            cap_max=max_gaussians,
            refine_start_iter=min(500, max(100, iterations // 6)),
            refine_stop_iter=refine_stop,
            refine_every=100,
            min_opacity=0.005,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state()
    else:
        grow_grad2d = 0.0008 if absgrad else 0.0002
        strategy = DefaultStrategy(
            prune_opa=0.005,
            grow_grad2d=grow_grad2d,
            refine_start_iter=min(500, max(100, iterations // 6)),
            refine_stop_iter=refine_stop,
            reset_every=3000,
            refine_every=100,
            absgrad=absgrad,
        )
        strategy.check_sanity(params, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    window = _gaussian_window(device=device)
    raster_mode = "antialiased" if antialiased else "classic"
    base_means_lr = optimizers["means"].param_groups[0]["lr"]
    final_means_lr = base_means_lr * 0.01

    emit(
        "started",
        init_gaussians=len(params["means"]),
        train_views=len(train_views),
        val_views=len(val_views),
        iterations=iterations,
        strategy=strategy_name,
        absgrad=absgrad,
        antialiased=antialiased,
        packed=packed,
        enable_tf32=enable_tf32,
        image_cache_mode=active_cache_mode,
        progressive_resolution=progressive_res,
        vram_limit_mb=round(vram_limit_mb, 1),
        vram_total_mb=vram_total_mb,
        scene_scale=round(scene_scale, 4),
    )

    t0 = time.perf_counter()
    last_log_t = t0
    last_log_step = start_step
    checkpoints: list[str] = []
    oom_events = 0
    final_loss = 0.0
    final_l1 = 0.0
    final_ssim = 0.0
    log_every = max(25, min(500, iterations // 20))
    rng = np.random.default_rng(int(cfg.get("seed", 42)) + start_step)

    order = rng.permutation(len(train_views))
    order_pos = 0
    step = start_step
    vram_guard_triggered = False

    def _resolution_scale_for_step(cur_step: int) -> float:
        if not progressive_res or len(progressive_sched) <= 1:
            return 1.0
        progress = cur_step / max(iterations, 1)
        if len(progressive_sched) == 3:
            if progress < 0.25:
                return progressive_sched[0]
            if progress < 0.55:
                return progressive_sched[1]
            return progressive_sched[2]
        idx = min(len(progressive_sched) - 1, int(progress * len(progressive_sched)))
        return progressive_sched[idx]

    try:
        for step in range(start_step, iterations):
            if cancel_file and cancel_file.exists():
                ckpt_file = ckpt_dir / f"ckpt_step_{step:06d}.pt"
                save_checkpoint(ckpt_file, step, params, optimizers, strategy_state, history)
                checkpoints.append(str(ckpt_file))
                emit("cancelled", step=step, checkpoint=str(ckpt_file))
                return 3

            if order_pos >= len(order):
                order = rng.permutation(len(train_views))
                order_pos = 0
            view = train_views[int(order[order_pos])]
            order_pos += 1

            t_ratio = min(1.0, step / max(iterations, 1))
            means_lr = base_means_lr * ((final_means_lr / max(base_means_lr, 1e-12)) ** t_ratio)
            optimizers["means"].param_groups[0]["lr"] = means_lr

            active_sh = min(sh_degree, step // 1000)
            res_scale = _resolution_scale_for_step(step)

            gt_full = _fetch_view_float_gpu(view, device)
            gt, K_use, w_use, h_use = _apply_resolution_scale(gt_full, view, res_scale, device)

            renders, _, info = gsplat.rasterization(
                means=params["means"],
                quats=params["quats"],
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=torch.cat([params["sh0"], params["shN"]], dim=1),
                viewmats=view["viewmat"],
                Ks=K_use,
                width=w_use,
                height=h_use,
                sh_degree=active_sh,
                packed=packed,
                absgrad=absgrad if strategy_name == "default" else False,
                rasterize_mode=raster_mode,
            )

            pred = renders[0]
            l1 = F.l1_loss(pred, gt)
            pred_bchw = pred.permute(2, 0, 1).unsqueeze(0).contiguous()
            gt_bchw = gt.permute(2, 0, 1).unsqueeze(0).contiguous()
            ssim_val = ssim_score(pred_bchw, gt_bchw, window)
            loss = 0.8 * l1 + 0.2 * (1.0 - ssim_val)

            if strategy_name == "default":
                strategy.step_pre_backward(params, optimizers, strategy_state, step, info)

            loss.backward()

            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)

            if strategy_name == "mcmc":
                strategy.step_post_backward(params, optimizers, strategy_state, step, info, lr=means_lr)
            else:
                if len(params["means"]) >= max_gaussians:
                    strategy.refine_stop_iter = min(strategy.refine_stop_iter, step)
                strategy.step_post_backward(params, optimizers, strategy_state, step, info, packed=packed)

            final_loss = float(loss.item())
            final_l1 = float(l1.item())
            final_ssim = float(ssim_val.item())

            if (step + 1) % log_every == 0 or step == iterations - 1:
                now = time.perf_counter()
                dt_win = max(1e-4, now - last_log_t)
                iter_per_sec = ((step + 1) - last_log_step) / dt_win
                last_log_t = now
                last_log_step = step + 1

                vram_mb = float(torch.cuda.memory_allocated(device) / (1024.0 * 1024.0))
                peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                train_psnr = psnr_score(torch.clamp(pred_bchw.detach(), 0.0, 1.0), gt_bchw)
                rec = {
                    "step": step + 1,
                    "iterations": iterations,
                    "loss": round(final_loss, 5),
                    "l1": round(final_l1, 5),
                    "ssim": round(final_ssim, 4),
                    "train_psnr": round(train_psnr, 3),
                    "num_gaussians": int(len(params["means"])),
                    "vram_mb": round(vram_mb, 1),
                    "peak_vram_mb": round(peak_mb, 1),
                    "vram_total_mb": vram_total_mb,
                    "iter_per_sec": round(iter_per_sec, 2),
                    "res_scale": round(res_scale, 2),
                    "elapsed_sec": round(now - t0, 2),
                }
                history.append(rec)
                emit("progress", **rec)
                if peak_mb > vram_limit_mb and strategy_name == "default" and not vram_guard_triggered:
                    vram_guard_triggered = True
                    strategy.refine_stop_iter = min(strategy.refine_stop_iter, step)
                    fb = (
                        f"Peak VRAM {peak_mb:.0f} MB exceeded guard {vram_limit_mb:.0f} MB at step {step + 1}; "
                        f"halted densification at {len(params['means']):,} Gaussians (may limit fine geometric detail)."
                    )
                    fallbacks.append(fb)
                    emit("warning", fallback=fb, message=fb)

            if checkpoint_every > 0 and (step + 1) % checkpoint_every == 0 and (step + 1) < iterations:
                ckpt_file = ckpt_dir / f"ckpt_step_{step + 1:06d}.pt"
                save_checkpoint(ckpt_file, step + 1, params, optimizers, strategy_state, history)
                checkpoints.append(str(ckpt_file))
                # Rolling checkpoint retention to prevent multi-GB accumulation
                step_ckpts = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
                while len(step_ckpts) > keep_last_checkpoints:
                    old = step_ckpts.pop(0)
                    old.unlink(missing_ok=True)
                emit("checkpoint", step=step + 1, path=str(ckpt_file))

    except torch.cuda.OutOfMemoryError as oom_exc:
        oom_events += 1
        torch.cuda.empty_cache()
        ckpt_file = ckpt_dir / f"ckpt_oom_step_{step:06d}.pt"
        try:
            save_checkpoint(ckpt_file, step, params, optimizers, strategy_state, history)
            checkpoints.append(str(ckpt_file))
        except Exception:
            pass
        emit("oom", step=step, message=str(oom_exc), checkpoint=str(ckpt_file) if ckpt_file.exists() else None)
        return 4

    raw_ply = output_dir / "raw_splats.ply"
    compressed_ply = output_dir / "model.compressed.ply"
    export_model_formats(params, raw_ply, compressed_ply)

    if cleanup_intermediates:
        # Remove intermediate optimizer checkpoints once final PLYs are safely exported
        for ck in ckpt_dir.glob("ckpt_*.pt"):
            ck.unlink(missing_ok=True)
        checkpoints = []
    else:
        final_ckpt = ckpt_dir / f"ckpt_final_{iterations:06d}.pt"
        save_checkpoint(final_ckpt, iterations, params, optimizers, strategy_state, history)
        checkpoints.append(str(final_ckpt))

    eval_views = val_views if val_views else train_views[: min(8, len(train_views))]
    eval_split = "val" if val_views else "train_fallback"
    eval_summary = evaluate_views(
        params=params,
        views=eval_views,
        sh_degree=sh_degree,
        antialiased=antialiased,
        renders_dir=output_dir / "eval_renders",
        device=device,
    )
    eval_summary["eval_split"] = eval_split

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
    duration_sec = time.perf_counter() - t0
    overall_ips = (iterations - start_step) / max(duration_sec, 1e-4)
    summary = {
        "trainer": "gsplat",
        "strategy": strategy_name,
        "iterations_completed": iterations,
        "final_loss": round(final_loss, 5),
        "final_l1_loss": round(final_l1, 5),
        "final_ssim_loss": round(1.0 - final_ssim, 5),
        "train_psnr_est": history[-1]["train_psnr"] if history else None,
        "num_gaussians": int(len(params["means"])),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "duration_sec": round(duration_sec, 3),
        "iter_per_sec": round(overall_ips, 2),
        "image_cache_mode": active_cache_mode,
        "resumed_from_checkpoint": resumed_path,
        "checkpoints": checkpoints,
        "oom_events": oom_events,
        "fallbacks": fallbacks,
        "raw_ply_path": str(raw_ply.resolve()),
        "compressed_ply_path": str(compressed_ply.resolve()),
        "history": history,
        "evaluation": eval_summary,
    }
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    emit("completed", summary_path=str(summary_path), **summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
