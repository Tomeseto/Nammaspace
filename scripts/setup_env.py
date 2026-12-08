"""Create the isolated Python 3.10 CUDA environment for gsplat using uv."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    uv = shutil.which("uv")
    if not uv:
        candidate = REPO_ROOT.parent / "NammaSpace" / "tools" / "uv" / "uv.exe"
        if candidate.is_file():
            uv = str(candidate)
    if not uv:
        print("Error: uv not found on PATH. Install uv from https://docs.astral.sh/uv/", file=sys.stderr)
        return 1

    env_dir = REPO_ROOT / "tools" / "splat-env"
    env_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([uv, "python", "install", "3.10"], check=True)
    subprocess.run([uv, "venv", "--python", "3.10", str(env_dir)], check=True)

    py = env_dir / "Scripts" / "python.exe"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "torch==2.4.1",
            "torchvision==0.19.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu124",
        ],
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(py),
            "-r",
            str(REPO_ROOT / "requirements-splat.txt"),
            "--find-links",
            "https://docs.gsplat.studio/whl/gsplat/",
        ],
        check=True,
    )
    print(f"Isolated gsplat environment ready at {env_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
