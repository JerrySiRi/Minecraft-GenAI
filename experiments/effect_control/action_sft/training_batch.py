"""Build a GameScaling SFT batch with loss on the final assistant reply."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT.parent.parent / "runtime/gamescaling-audit/model"


def render_prompt(processor, messages, prefill=""):
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    ) + prefill


def load_images(messages, root):
    images = []
    for message in messages:
        if isinstance(message["content"], list):
            for item in message["content"]:
                if item["type"] == "image":
                    with Image.open(root / item["path"]) as image:
                        images.append(image.convert("RGB"))
    return images


def make_batch(processor, rows, root=ROOT):
    texts = []
    images = []
    targets = []
    for row in rows:
        messages = row["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"Missing assistant target in {row['id']}")
        prompt = render_prompt(processor, messages[:-1], row.get("assistant_prefill", ""))
        full = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        if not full.startswith(prompt):
            raise ValueError("Chat template changed the prompt before the answer")
        texts.append(full)
        targets.append(processor.tokenizer.encode(full[len(prompt):], add_special_tokens=False))
        images.extend(load_images(messages[:-1], root))

    batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
    labels = torch.full_like(batch["input_ids"], -100)
    for index, tokens in enumerate(targets):
        used = batch["attention_mask"][index].nonzero(as_tuple=True)[0]
        if not tokens or len(tokens) >= len(used):
            raise ValueError("Empty prompt or target")
        positions = used[-len(tokens):]
        if batch["input_ids"][index, positions].tolist() != tokens:
            raise ValueError("Target tokens disagree with the rendered conversation")
        labels[index, positions] = batch["input_ids"][index, positions]
    batch["labels"] = labels
    return batch


def main():
    from transformers import AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Local GameScaling checkpoint or processor directory")
    parser.add_argument("--rows", type=Path, default=ROOT / "sft-review.jsonl",
                        help="Training JSONL. Image paths are relative to its directory.")
    parser.add_argument("--report", type=Path, default=ROOT / "training-check.json")
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    torch.set_num_threads(2)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    # Put the last row first so mixed-objective pilot files also exercise padding.
    mixed = rows[-1:] + rows[:-1]
    checked = []
    for offset in range(0, len(mixed), 3):
        group = mixed[offset:offset + 3]
        batch = make_batch(processor, group, args.rows.resolve().parent)
        image_count = batch["image_grid_thw"].shape[0]
        if image_count != sum(len(row["frame_ticks"]) for row in group):
            raise ValueError("Frame count disagrees with the processor output")
        for index, row in enumerate(group):
            active = batch["labels"][index] != -100
            answer = processor.tokenizer.decode(
                batch["labels"][index, active].tolist(), skip_special_tokens=False
            )
            generated_answer = row["messages"][-1]["content"].removeprefix(row.get("assistant_prefill", ""))
            if generated_answer not in answer or "<|image_pad|>" in answer:
                raise ValueError(f"Wrong supervised text for {row['id']}")
            checked.append({
                "case": row["case"],
                "objective": row["objective"],
                "supervised_tokens": active.sum().item(),
                "masked_prompt_tokens": (batch["attention_mask"][index].sum() - active.sum()).item(),
            })
    report = {"rows": len(checked), "processor": type(processor).__name__, "checked": checked}
    args.report.write_text(json.dumps(report, indent=2))
    print(f"Checked images and answer-only loss masks for all {len(checked)} examples.")


if __name__ == "__main__":
    main()
