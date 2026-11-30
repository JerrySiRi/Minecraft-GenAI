"""Load the actual player and decode one held-out iron decision without Minecraft."""
import argparse
import json
from PIL import Image

from mcu_gamescaling import GameScalingPolicy, HERE
from native import gamescaling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    case = json.loads((HERE / "smoke/case.json").read_text())
    policy = GameScalingPolicy("mine_iron_ore", case["task"], tuned=not args.base_only)
    images = []
    for name in case["frames"]:
        with Image.open(HERE / "smoke" / name) as image:
            images.append(image.convert("RGB"))
    try:
        reply = policy.act(case["task"], images, case["history"], case["guide"],
                           feedback=True, frame_steps=case["ticks"])
        parsed = gamescaling(reply["text"])
        print(reply["text"])
        if not parsed.valid or parsed.dropped_keys or len(parsed.ticks) != 4:
            raise SystemExit(f"Invalid native action: {parsed.error}, dropped={parsed.dropped_keys}")
        print(f"PASS: decoded four native ticks from frames {case['ticks']}")
    finally:
        policy.close()


if __name__ == "__main__":
    main()
