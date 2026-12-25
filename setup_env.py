"""One command for a local Python 3.11 environment and pinned model snapshots."""

import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info[:2] != (3, 11):
        sys.exit("Start this setup with Python 3.11.")
    for program in ("ffmpeg", "ffprobe"):
        if not shutil.which(program):
            sys.exit(f"Install FFmpeg with {program} on PATH first.")
    env = ROOT / ".venv"
    py = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        venv.create(env, with_pip=True)
    for args in (
        ["pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"],
        ["pip", "check"],
        ["src.models"],
    ):
        subprocess.run([str(py), "-m", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
