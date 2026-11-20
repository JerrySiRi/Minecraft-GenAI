"""Download the pinned official Qwen checkpoint and verify every file."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=Path(os.environ.get("MODEL_ROOT", "/models")))
    manifests = {"Qwen2.5-VL-3B-Instruct": "qwen-assets.json",
                 "Qwen3.5-2B": "Qwen3.5-2B-assets.json", "Qwen3.5-4B": "Qwen3.5-4B-assets.json"}
    parser.add_argument("--model", choices=manifests, default="Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parents[2] / "docker/quickstart" / manifests[args.model]).read_text())
    root = args.models_root / args.model
    root.mkdir(parents=True, exist_ok=True)

    def verify(path, entry):
        sha = hashlib.sha256()
        git = hashlib.sha1(f"blob {entry['size']}\0".encode())
        if path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Incorrect file size: {path}")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                sha.update(chunk)
                git.update(chunk)
        if entry["sha256"]:
            valid = sha.hexdigest() == entry["sha256"]
        else:
            valid = git.hexdigest() == entry["git_blob"]
        if not valid:
            raise RuntimeError(f"Checksum mismatch: {path}")
        return sha.hexdigest()

    def fetch(entry):
        dest = root / entry["name"]
        if not dest.exists():
            partial = dest.with_suffix(dest.suffix + ".partial")
            for attempt in range(3):
                try:
                    url = f"https://huggingface.co/{manifest['repo']}/resolve/{manifest['revision']}/{entry['name']}"
                    print(f"Downloading {entry['name']} ({entry['size']/1024**2:.1f} MiB)", flush=True)
                    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
                        total, next_report = 0, 512 * 1024**2
                        while chunk := response.read(4 * 1024**2):
                            out.write(chunk)
                            total += len(chunk)
                            if total >= next_report:
                                print(f"{entry['name']}: {total/1024**2:.0f} MiB", flush=True)
                                next_report += 512 * 1024**2
                    digest = verify(partial, entry)
                    partial.replace(dest)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        else:
            digest = verify(dest, entry)
        print(f"Verified {entry['name']}", flush=True)
        return entry["name"], digest

    with ThreadPoolExecutor(max_workers=2) as pool:
        hashes = dict(pool.map(fetch, manifest["files"]))
    (root / "provenance.json").write_text(json.dumps({
        "repo": manifest["repo"], "revision": manifest["revision"], "files": hashes,
    }, indent=2) + "\n")
    print(f"Qwen checkpoint ready: {root}", flush=True)


if __name__ == "__main__":
    main()
