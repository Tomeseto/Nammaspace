# Polycam V2

An open, modular, end-to-end video-based 3D reconstruction application that converts standard smartphone `.mp4` and `.mov` recordings into navigable 3D Gaussian Splatting scenes and optional meshes without requiring LiDAR, ARKit poses, or proprietary cloud services.

## Verified Development Hardware & Environment
- **OS**: Windows 11 (native execution; WSL2 not required for the baseline stack)
- **CPU / RAM**: Intel Core i7-13620H (10 cores / 16 threads), 16 GB RAM
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), CUDA driver 621.47 (CUDA 13.5 UMD)
- **Python**: 3.14.6 (API, orchestration, OpenCV, Open3D, evaluation) + isolated Python 3.10.19 (`torch==2.4.1+cu124`, `gsplat==1.5.3+pt24cu124`)
- **Node.js**: v26.2.0 / npm 11.13.0 (React + TypeScript + Three.js + Spark web viewer)
- **External CLIs**: FFmpeg 8.1.3, COLMAP 4.2.1 (CUDA)

## Quick Start

### 1. Configure Environment & External Tools
```powershell
python -m pip install -e ".[dev]"
python scripts/setup_tools.py --check
```
Configure `config/local_tools.json` or environment variables (`POLYCAM_STORAGE_DIR`, `POLYCAM_FFMPEG_BIN`, `POLYCAM_COLMAP_BIN`, `POLYCAM_SPLAT_PYTHON`, `POLYCAM_OPENMVS_DIR`) if binaries are installed in custom locations. See `scripts/setup_tools.py` for pinned official downloads.

### 2. Build Frontend
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Run CLI Reconstruction Pipeline
```powershell
python scripts/run_pipeline.py --video path/to/room.mp4 --project-name my-room --preset balanced
```

### 4. Start Web Application (Backend + UI)
```powershell
python scripts/run_server.py --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in a WebGL2/WebGPU-capable browser.

### 5. Run Tests
```powershell
pytest
```

## Documentation Index
- [Architecture](ARCHITECTURE.md)
- [Technology Research & Licensing](TECHNOLOGY_RESEARCH.md)
- [Architectural Decisions](DECISIONS.md)
- [Development Plan](PLANS.md)
- [Evaluation Methodology](EVALUATION.md)
- [Experiments Registry](EXPERIMENTS.md)
- [Known Issues & Limitations](KNOWN_ISSUES.md)
- [Agent Guidelines](AGENTS.md)
- [Session Handoff](HANDOFF.md)
- [Capture Guide](config/capture_guide.md)
