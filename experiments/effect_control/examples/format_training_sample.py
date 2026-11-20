"""Export one real dataset sample as a readable, self-contained adapter preview.

Requires FFmpeg and Pillow, but no model weights, GPU, network, or Minecraft.
"""

import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path

from ..preprocessing.dataset import TrajectoryDataset, ViewConfig
from ..preprocessing.formatter import format_example, load_config, load_images


def write_preview(sample, formatted, images, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("sample", sample), ("formatted", formatted)):
        (output / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
    sections, image_index = [], 0
    for message in formatted["messages"]:
        lines = [message["role"].upper()]
        for block in message["content"]:
            if block["type"] == "text":
                lines.append(block["text"])
            else:
                image_index += 1
                lines.append(f"[image {image_index}]")
        sections.append("\n".join(lines))
    prompt = "\n\n".join(sections)
    (output / "prompt.txt").write_text(prompt + "\n")
    (output / "target.txt").write_text(formatted["target_text"] + "\n")
    figures = []
    for i, (image, ref) in enumerate(zip(images, formatted["images"]), 1):
        stream = BytesIO()
        image.save(stream, format="PNG")
        png = stream.getvalue()
        (output / f"frame-{i}.png").write_bytes(png)
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        figures.append(f'<figure><img alt="Screenshot {i}" src="{url}">'
                       f'<figcaption>Image {i} · source video frame {ref["index"]}</figcaption></figure>')
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dataset → model formatter example</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;background:#f5f7fa;color:#17212d;margin:0;padding:24px;max-width:1400px;margin-inline:auto}}
h1{{font-size:28px}} h2{{font-size:20px}} .frames{{display:flex;gap:12px;flex-wrap:wrap}}
figure{{margin:0;flex:1;min-width:260px}} img{{width:100%;display:block}} figcaption{{color:#526070;font-size:14px}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:16px;border:1px solid #dce1e8;border-radius:8px;font:14px/1.5 monospace}}
.note{{background:#fff4d5;padding:12px 16px;border-radius:8px}} code{{font-size:14px}}
</style>
<h1>One dataset sample → model messages + target</h1>
<p>Sample <code>{escape(sample['id'])}</code>. Working action-only example using the executor's action format.</p>
<h2>1. Images supplied to the model</h2><div class="frames">{''.join(figures)}</div>
<p>Decoded at {images[0].width} × {images[0].height}. The model processor may resize further.</p>
<h2>2. Exact input messages</h2><pre>{escape(prompt)}</pre>
<h2>3. Training target — withheld from the input</h2><pre>{escape(formatted['target_text'])}</pre>
<p class="note">One tick per action. The formatter uses the existing move/pitch/yaw/button fields.
Camera deltas retain their recorded values without rounding.</p>
<h2>What this demonstrates</h2>
<p>The loader supplies the sample; the formatter builds the input messages and separate next-action target.
History and target controls are expressed in the executor's format. Inventory, events, source IDs, and future frames are not added to the prompt.
No consequence labels or task-progress memory are invented. Token loss masks, batching, training, and live harness wiring remain separate work.</p>
<details><summary>Source metadata (audit only; not model input)</summary><pre>{escape(json.dumps(formatted['source'], indent=2))}</pre></details>
</html>'''
    (output / "preview.html").write_text(html)
    return {"preview": str((output / "preview.html").resolve()),
            "sample_id": sample["id"], "target_text": formatted["target_text"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--config", help="Formatter JSON with relative prompt paths")
    parser.add_argument("--view", help="JSON with dataset ViewConfig fields")
    parser.add_argument("--output", required=True, help="New output directory")
    args = parser.parse_args()
    view = ViewConfig(**json.loads(Path(args.view).read_text())) if args.view else ViewConfig()
    dataset = TrajectoryDataset(args.dataset, view)
    sample = dataset[args.index]
    formatted = format_example(sample, load_config(args.config))
    print(json.dumps(write_preview(sample, formatted, load_images(dataset.root, formatted), args.output), indent=2))


if __name__ == "__main__":
    main()
