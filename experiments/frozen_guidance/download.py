"""Download the pinned baseline checkpoints outside Git."""
import argparse
import json
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('/10623_GenAI/models'))
    a=p.parse_args()
    manifest=json.loads(Path(__file__).with_name('models.json').read_text())
    for name,spec in manifest['models'].items():
        path=snapshot_download(spec['repo_id'],revision=spec['revision'],local_dir=a.root/spec['directory'],
            ignore_patterns=spec.get('ignore_patterns'),max_workers=4)
        print(name,path,flush=True)

if __name__=='__main__': main()
