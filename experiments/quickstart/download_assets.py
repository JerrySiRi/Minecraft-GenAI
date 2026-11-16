"""Download revision-pinned engine and VPT assets, checking each SHA-256."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request
import zipfile

ENGINE_ASSETS = [
    ("CraftJarvis/SimulatorEngine", "48d4809cfddc7e2b85295e8c39b3c5e8c6d46ae7", "engine.zip", "assets",
     "293fac6ac72245b3365dce0e8bfbb6396fb94df29b23b6538f3bd7e2eec13ec6"),
]
MODEL_ASSETS = {"1x": [
    ("CraftJarvis/MineStudio_VPT.foundation_model_1x", "17a5f43b30c4f734489902fdc6a55bf47781be3a", "config.json", "models/vpt-1x",
     "d088a1f68ca44cac73d0efe1af7b7df4ade5994b39360da7fe74cfb6b282cbd2"),
    ("CraftJarvis/MineStudio_VPT.foundation_model_1x", "17a5f43b30c4f734489902fdc6a55bf47781be3a", "model.safetensors", "models/vpt-1x",
     "475fbd0df655ad77c3e3f602d157f4273032bff8e6e82c3863a992f5b03753f9"),
], "3x": [
    ("CraftJarvis/MineStudio_VPT.bc_early_game_3x", "e1f124c003fa322ae1e0a07465c090b421586b04", "config.json", "models/vpt-3x",
     "5809545113fab06897ecf588509bb28db5548b4846c09ef294085a881edce6c8"),
    ("CraftJarvis/MineStudio_VPT.bc_early_game_3x", "e1f124c003fa322ae1e0a07465c090b421586b04", "model.safetensors", "models/vpt-3x",
     "7000dba2fb53945045c43532e88b12cf161f3a30867402973a86b623aa367d03"),
]}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, default=os.environ.get("MODEL_ROOT"))
    parser.add_argument("--model", choices=MODEL_ASSETS, default=os.environ.get("VPT_VARIANT", "3x"))
    parser.add_argument("--engine-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    models_root = (args.models_root or root / "models").resolve()
    manifest = []
    for repo, revision, filename, directory, expected in ENGINE_ASSETS + ([] if args.engine_only else MODEL_ASSETS[args.model]):
        dest = (models_root / Path(directory).relative_to("models") / filename
                if directory.startswith("models/") else root / directory / filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            partial = dest.with_suffix(dest.suffix + ".partial")
            print(f"Downloading {repo}/{filename}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
                downloaded = 0
                next_report = 256 * 1024 * 1024
                while chunk := response.read(1024*1024):
                    out.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        print(f"  {filename}: {downloaded / (1024**2):.0f} MiB downloaded", flush=True)
                        next_report += 256 * 1024 * 1024
            if sha256(partial) != expected:
                raise RuntimeError(f"Checksum mismatch: {partial}")
            partial.replace(dest)
        if sha256(dest) != expected:
            raise RuntimeError(f"Checksum mismatch: {dest}; move it aside and retry")
        manifest.append(dict(repo=repo, revision=revision, file=filename, sha256=expected))
    jar = root / "assets/engine/build/libs/mcprec-6.13.jar"
    if not jar.exists():
        with zipfile.ZipFile(root / "assets/engine.zip") as archive:
            if not all((root / "assets" / name).resolve().is_relative_to(root / "assets") for name in archive.namelist()):
                raise RuntimeError("Unsafe archive path")
            archive.extractall(root / "assets")
    (root / "assets-manifest.json").write_text(json.dumps(manifest, indent=2))
    if not args.engine_only:
        (models_root / f"vpt-{args.model}/provenance.json").write_text(json.dumps({
            "repo": MODEL_ASSETS[args.model][0][0], "revision": MODEL_ASSETS[args.model][0][1],
            "files": {row[2]: row[4] for row in MODEL_ASSETS[args.model]},
        }, indent=2))
    print("Verified engine assets." if args.engine_only else f"Verified engine and VPT {args.model} assets.", flush=True)


if __name__ == "__main__":
    main()
