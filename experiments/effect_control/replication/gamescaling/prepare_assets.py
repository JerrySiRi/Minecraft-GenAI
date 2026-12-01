"""Download the exact public model and simulator revisions used in this run."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    from huggingface_hub import hf_hub_download, snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(Path(__file__).with_name("settings.json").read_text())
    model, engine = settings["model"], settings["engine"]
    snapshot_download(model["repo"], revision=model["revision"], local_dir=str(args.weights))
    path = hf_hub_download(engine["repo"], engine["filename"], revision=engine["revision"], local_dir=str(args.assets))
    root = args.assets.resolve()
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            (root / entry.filename).resolve().relative_to(root)
        z.extractall(root)
    jar = root / "engine/build/libs/mcprec-6.13.jar"
    assert hashlib.sha256(jar.read_bytes()).hexdigest() == engine["jar_sha256"]
    print(json.dumps({"weights":str(args.weights.resolve()), "assets":str(root), "engine_verified":True}))


if __name__ == "__main__":
    main()
