"""Read-only runtime report. This does not launch Minecraft or download weights."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def probe(command, timeout=10):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"returncode": result.returncode, "output": (result.stdout + result.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def report():
    packages = {}
    for name in ("numpy", "torch", "torchvision", "transformers", "accelerate", "peft",
                 "gymnasium", "lightning", "opencv-python", "Pillow", "minestudio"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result = {
        "platform": platform.platform(), "python": sys.version, "executable": sys.executable,
        "packages": packages, "java": probe(["java", "-version"]),
        "gpu": probe(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "xvfb_run": shutil.which("xvfb-run"), "cwd_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "minestudio_dir": os.environ.get("MINESTUDIO_DIR"),
        "checks": {"supported_platform": sys.platform == "linux", "python_version": sys.version_info >= (3, 10)},
    }
    if packages["torch"]:
        result["torch_runtime"] = probe([sys.executable, "-c",
            "import torch; print('cuda_available=', torch.cuda.is_available()); print('cuda_version=', torch.version.cuda)"], 30)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = json.dumps(report(), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
