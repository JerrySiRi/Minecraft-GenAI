"""python -m experiments.effect_control.preprocessing --manifest ... --output ..."""
import argparse
import json

from .pipeline import convert_manifest


def main():
    parser = argparse.ArgumentParser(description="Convert reviewed VPT/MineStudio trajectories to action-training samples.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = convert_manifest(args.manifest, args.output)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
