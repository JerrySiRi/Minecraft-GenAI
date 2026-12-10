"""Fit the report's guide writer on recorded controls, images and teacher labels."""

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor
from experiments.effect_control.action_sft.train_actions import TARGETS
from .encoding import encode
from .writer_format import WriterFormat


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def gpu_inputs(inputs):
    return {
        k: v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }


@torch.no_grad()
def freeze_input(model, inputs, y, verify=False):
    data = gpu_inputs(inputs)
    core = model.model
    ids = data["input_ids"]
    attention = data["attention_mask"]
    grid = data["image_grid_thw"]
    image = core.get_image_features(data["pixel_values"], grid, return_dict=True)
    visual = torch.cat(image.pooler_output, dim=0)
    embeds = core.get_input_embeddings()(ids)
    mask, _ = core.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=visual)
    embeds = embeds.masked_scatter(mask, visual.to(embeds))
    pos = core.compute_3d_position_ids(
        input_ids=ids,
        inputs_embeds=embeds,
        image_grid_thw=grid,
        attention_mask=attention,
        mm_token_type_ids=data["mm_token_type_ids"],
    )
    packed = dict(inputs_embeds=embeds, attention_mask=attention, position_ids=pos)
    if verify:
        kwargs = dict(logits_to_keep=y.numel() + 1, use_cache=False)
        a = model(**data, **kwargs).logits
        b = model(**packed, **kwargs).logits
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        print("Native and cached forward logits match exactly.", flush=True)
    return {k: v.cpu() for k, v in packed.items()}, y


def pack(entries):
    k = max(len(y) for _, y in entries)
    length = max(x["attention_mask"].shape[-1] for x, _ in entries)
    ids = []
    pos = []
    mask = []
    labels = []
    for x, y in entries:
        diff = length - x["attention_mask"].shape[-1]
        ids.append(nn.pad(x["inputs_embeds"], (0, 0, diff, 0)))
        pos.append(nn.pad(x["position_ids"], (diff, 0)))
        mask.append(nn.pad(x["attention_mask"], (diff, 0)))
        labels.append(nn.pad(y, (k - len(y), 0), value=-100))
    inp = dict(
        inputs_embeds=torch.cat(ids).to("cuda"),
        position_ids=torch.cat(pos, dim=1).to("cuda"),
        attention_mask=torch.cat(mask).to("cuda"),
    )
    return inp, torch.stack(labels).to("cuda")


def losses(model, entries):
    packed, y = pack(entries)
    logits = model(**packed, use_cache=False, logits_to_keep=y.shape[1] + 1).logits[:, :-1].float()
    row = nn.cross_entropy(logits.transpose(1, 2), y, reduction="none", ignore_index=-100)
    return [row[i, -len(e[1]) :] for i, e in enumerate(entries)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--no-epoch-saves", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(762)
    fmt = WriterFormat("evidence")
    rows = json.loads(args.set.read_text())
    assert {r["split"] for r in rows} == {"train"}
    lookup = {r["id"]: r for r in rows}
    assert len(lookup) == len(rows)
    proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
        attn_implementation="sdpa",
    )
    model.eval()
    cache = {}
    for i, r in enumerate(rows):
        assert len(r["views"]) == 1
        inp, y = encode(proc, dict(messages=r["views"][0]), r["target"], fmt, r["evidence"])
        cache[r["id"]] = freeze_input(model, inp, y, verify=i == 0)
    del inp
    with torch.inference_mode():
        probe = [cache[rows[i]["id"]] for i in (0, -1)]
        separate = [losses(model, [x])[0] for x in probe]
        together = losses(model, probe)
        differences = [abs(a.mean().item() - b.mean().item()) for a, b in zip(separate, together)]
        if max(differences) > 0.08:
            print("Batched/single CE discrepancy. Falling back to microbatch one.", differences, flush=True)
            args.micro = 1
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    pars = [p for p in model.parameters() if p.requires_grad]
    assert pars and all("language_model" in n for n, p in model.named_parameters() if p.requires_grad)
    opt = torch.optim.AdamW(pars, lr=args.lr, weight_decay=0.01)
    notes = dict(
        parent=str(args.model),
        teacher_target_sha256=hashlib.sha256(args.set.read_bytes()).hexdigest(),
        rank=16,
        alpha=32,
        seed=762,
        passes=args.epochs,
        learning_rate=args.lr,
        trainable=sum(p.numel() for p in pars),
        probe_mean_loss_errors=differences,
        microbatch=args.micro,
        weight_decay=0.01,
        gradient_clip=1.0,
        objective="evidence + player guide",
        optimizer="AdamW",
        effective_batch=4,
        preparation_seconds=round(time.monotonic() - start, 2),
    )
    history = []
    steps = 0
    for ep in range(args.epochs):
        ids = list(lookup)
        random.Random(1300 + ep).shuffle(ids)
        batches = math.ceil(len(ids) / 4)
        size, rem = divmod(len(ids), batches)
        for b in range(batches):
            at = size * b + min(b, rem)
            group = ids[at : at + size + int(b < rem)]
            opt.zero_grad(set_to_none=True)
            micro = args.micro
            for n in range(0, len(group), micro):
                sub = group[n : n + micro]
                # Sorting tiny microbatches is unnecessary; keep order reproducible.
                positive = losses(model, [cache[k] for k in sub])
                ce = torch.stack([p.mean() for p in positive])
                total = ce.sum()
                if not torch.isfinite(total):
                    raise ValueError("Nonfinite training loss")
                (total / len(group)).backward()
                history.extend(
                    dict(epoch=ep + 1, id=k, loss=float(v)) for k, v in zip(sub, ce.detach().cpu())
                )
                del positive, total, ce
            torch.nn.utils.clip_grad_norm_(pars, 1.0, error_if_nonfinite=True)
            opt.step()
            steps += 1
            if steps % 6 == 0 or steps == 1:
                progress = dict(
                    step=steps,
                    total=args.epochs * batches,
                    elapsed=round(time.monotonic() - start),
                    peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                )
                write(args.out / "progress.json", progress)
                print(progress, flush=True)
        where = args.out if ep + 1 == args.epochs else args.out / f"epoch-{ep+1}"
        if ep + 1 == args.epochs or not args.no_epoch_saves:
            model.save_pretrained(where)
            write(where / "writer-format.json", asdict(fmt))
        print(
            "epoch", ep + 1, "mean loss", sum(x["loss"] for x in history[-len(ids) :]) / len(ids), flush=True
        )
        write(
            args.out / "training.json",
            dict(
                **notes,
                epochs_complete=ep + 1,
                seconds=round(time.monotonic() - start, 2),
                steps=steps,
                history=history,
            ),
        )


if __name__ == "__main__":
    main()
