"""Batched greedy deployment evaluation, with resumable outputs tied to the actual checkpoint and prompt bytes."""

import argparse, hashlib, json, time
from pathlib import Path
import torch
import torch.nn.functional as fn
from peft import PeftModel
from transformers import AutoProcessor, AutoModelForImageTextToText
from .encoding import encode_prompt
from .writer_format import WriterFormat


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def collate(tensors, pad):
    maxl = max(x["input_ids"].shape[1] for x in tensors)
    out = {}
    keys = set(tensors[0].keys())
    assert all(set(t.keys()) == keys for t in tensors), keys
    for k in keys:
        if k in ("attention_mask", "input_ids", "token_type_ids", "mm_token_type_ids"):
            fill = pad if k == "input_ids" else 0
            out[k] = torch.cat([fn.pad(t[k], (maxl - t[k].shape[1], 0), value=fill) for t in tensors], dim=0)
        elif k in ("pixel_values", "image_grid_thw"):
            out[k] = torch.cat([t[k] for t in tensors], dim=0)
        else:
            raise ValueError("Unsupported tensor " + k)
    return {k: v.to("cuda") for k, v in out.items()}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("Batch size must be positive")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    start = time.monotonic()
    rows = read(args.inputs)
    assert len(rows) == len({r["id"] for r in rows})
    fmt = WriterFormat(**read(args.checkpoint / "writer-format.json"))
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.checkpoint, is_trainable=False).merge_and_unload()
    model.eval()
    pad = proc.tokenizer.pad_token_id
    meta = dict(
        checkpoint=str(args.checkpoint),
        writer_format=read(args.checkpoint / "writer-format.json"),
        batch=args.batch,
        inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        weights_sha256=hashlib.sha256(
            (args.checkpoint / "adapter_model.safetensors").read_bytes()
        ).hexdigest(),
    )
    out = {}
    receipt = args.out.with_suffix(".receipt.json")
    journal = args.out.with_suffix(".partial.jsonl")
    if receipt.exists():
        assert all(read(receipt)[k] == v for k, v in meta.items()), "Existing output from different run"
    else:
        assert not journal.exists()
        write(receipt, meta)
    if journal.exists():
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            out[record["id"]] = record
    todo = [r for r in rows if r["id"] not in out]
    for n in range(0, len(todo), args.batch):
        batch = todo[n : n + args.batch]
        encoded = [encode_prompt(proc, r["messages"], fmt) for r in batch]
        inp = collate(encoded, pad)
        tokens = model.generate(
            **inp, max_new_tokens=fmt.max_new_tokens, do_sample=False, use_cache=True, pad_token_id=pad
        )[:, inp["input_ids"].shape[1] :].cpu()
        records = []
        for r, ids in zip(batch, tokens):
            vals = ids.tolist()
            end = proc.tokenizer.convert_tokens_to_ids("<|im_end|>")
            if end in vals:
                vals = vals[: vals.index(end) + 1]
            raw = proc.tokenizer.decode(vals, skip_special_tokens=False)
            answer = fmt.parse(raw)
            item = dict(
                id=r["id"],
                condition=r.get("condition"),
                raw=raw,
                accepted=answer is not None,
                evidence=answer[0] if answer else None,
                player_guide=answer[1] if answer else None,
                output_tokens=len(vals),
            )
            out[r["id"]] = item
            records.append(item)
        with journal.open("a") as f:
            for rr in records:
                f.write(json.dumps(rr, ensure_ascii=False) + "\n")
        if ((n // args.batch) % 5) == 0:
            print(len(out), "/", len(rows), "elapsed", round(time.monotonic() - start), flush=True)
    write(
        args.out,
        dict(**meta, seconds=round(time.monotonic() - start, 2), predictions=[out[r["id"]] for r in rows]),
    )


if __name__ == "__main__":
    main()
