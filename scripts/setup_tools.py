"""Check or install pinned external CLI binaries (COLMAP 4.2.1, FFmpeg 8.1.3) into tools/."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from polycam_v2.config.settings import resolve_settings  # noqa: E402

PINNED_TOOLS = {
    "colmap-cuda": {
        "url": "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip",
        "sha256": "e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881",
        "dest": "colmap-cuda",
    },
    "colmap-nocuda": {
        "url": "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-nocuda.zip",
        "sha256": "c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae",
        "dest": "colmap",
    },
    "ffmpeg-8.1": {
        "url": "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-win64-gpl-8.1.zip",
        "dest": "ffmpeg",
    },
    "vocab-tree-256k": {
        "url": "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words256K.bin",
        "dest": "colmap-vocab/vocab_tree_faiss_flickr100K_words256K.bin",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_tools() -> int:
    settings = resolve_settings()
    tools = settings.tools
    print("Polycam V2 Tool & Storage Diagnostics")
    print(f"  Storage root     : {settings.storage.root_dir}")
    print(f"  ffmpeg           : {tools.ffmpeg_bin or 'MISSING'}")
    print(f"  ffprobe          : {tools.ffprobe_bin or 'MISSING'}")
    print(f"  colmap           : {tools.colmap_bin or 'MISSING'}")
    print(f"  splat_python     : {tools.splat_python or 'MISSING'}")
    print(f"  splat_transform  : {tools.splat_transform_bin or 'OPTIONAL / MISSING'}")
    print(f"  openmvs_dir      : {tools.openmvs_dir or 'OPTIONAL / MISSING'}")
    print(f"  vocab_tree       : {tools.vocab_tree_path or 'OPTIONAL / MISSING'}")

    ok = bool(tools.ffmpeg_bin and tools.ffprobe_bin and tools.colmap_bin and tools.splat_python)
    if tools.splat_python:
        proc = subprocess.run(
            [tools.splat_python, "-B", "-c", "import torch, gsplat; print(torch.__version__, torch.cuda.is_available(), gsplat.__version__)"],
            capture_output=True,
            text=True,
        )
        print(f"  gsplat check     : {proc.stdout.strip() or proc.stderr.strip()}")
        if proc.returncode != 0:
            ok = False
    return 0 if ok else 1


def install_colmap(cuda: bool = True) -> None:
    key = "colmap-cuda" if cuda else "colmap-nocuda"
    spec = PINNED_TOOLS[key]
    tools_dir = REPO_ROOT / "tools"
    dl_dir = tools_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive = dl_dir / Path(spec["url"]).name
    if not archive.exists():
        print(f"Downloading {spec['url']} ...")
        with urllib.request.urlopen(spec["url"], timeout=120) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    digest = _sha256(archive)
    if digest != spec["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {archive}: got {digest}, expected {spec['sha256']}")
    dest = tools_dir / spec["dest"]
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            target = (dest / member).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"Unsafe zip member: {member}")
        z.extractall(dest)
    print(f"Installed {key} to {dest}")


def install_ffmpeg() -> None:
    spec = PINNED_TOOLS["ffmpeg-8.1"]
    tools_dir = REPO_ROOT / "tools"
    dl_dir = tools_dir / "downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)
    archive = dl_dir / Path(spec["url"]).name
    if not archive.exists():
        print(f"Downloading {spec['url']} ...")
        with urllib.request.urlopen(spec["url"], timeout=180) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    with zipfile.ZipFile(archive) as z:
        z.extractall(tools_dir)
    for d in tools_dir.glob("ffmpeg-n8.1*"):
        dest = tools_dir / "ffmpeg"
        if dest.exists():
            shutil.rmtree(dest)
        d.rename(dest)
        break
    print(f"Installed FFmpeg 8.1 to {tools_dir / 'ffmpeg'}")


def install_vocab_tree() -> None:
    spec = PINNED_TOOLS["vocab-tree-256k"]
    dest = REPO_ROOT / "tools" / spec["dest"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {spec['url']} ...")
        with urllib.request.urlopen(spec["url"], timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    print(f"Installed COLMAP Faiss vocab tree to {dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check or install Polycam V2 external reconstruction tools")
    parser.add_argument("--check", action="store_true", help="Inspect tool paths and runtime health")
    parser.add_argument("--install-colmap", action="store_true", help="Download and verify pinned COLMAP 4.2.1 Windows release")
    parser.add_argument("--install-ffmpeg", action="store_true", help="Download FFmpeg 8.1 Windows GPL release")
    parser.add_argument("--install-vocab-tree", action="store_true", help="Download COLMAP 4.x Faiss 256K vocabulary tree")
    parser.add_argument("--nocuda", action="store_true", help="Install CPU-only COLMAP instead of CUDA")
    args = parser.parse_args()

    if args.install_colmap:
        install_colmap(cuda=not args.nocuda)
    if args.install_ffmpeg:
        install_ffmpeg()
    if args.install_vocab_tree:
        install_vocab_tree()
    return check_tools()


if __name__ == "__main__":
    sys.exit(main())
