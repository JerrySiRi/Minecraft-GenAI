"""One-epoch GameScaling action-and-explanation SFT with a language-only LoRA."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import zipfile

MODEL_ID = "THUSI-Lab/GameScaling-2B-S1"
REVISION = "e7d3a73d8a4878c14d6d5a29b223e5ffb580cfa7"
WEIGHTS_SHA = "320dd2f7e1804faceae76fbfd6bfb83f17c9294a369bebf07cf1f3278dec3351"
HOLDOUT_SEED = "cmu-action-pilot-001"
TARGETS = r".*language_model\.layers\.\d+\.(?:self_attn|linear_attn|mlp)\.(?:q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj|gate_proj|up_proj|down_proj)"


def emit(event, **values):
    print(json.dumps({"event": event, **values}), flush=True)


def split_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    eligible = [r for r in rows if r["id"].split("/")[0] != "collect_toy_oak" or r["label_review"] == "reviewed"]
    assert len({r["id"] for r in eligible}) == len(eligible)
    assert all(r["source"]["split"] == "train" for r in eligible)
    worlds = sorted({r["source"]["world_seed"] for r in eligible})
    worlds.sort(key=lambda w: hashlib.sha256(f"{HOLDOUT_SEED}/{w}".encode()).digest())
    tasks = sorted({r["id"].split("/")[0] for r in eligible})
    held = set()
    for task in tasks:
        pool = {r["source"]["world_seed"] for r in eligible if r["id"].startswith(task + "/")}
        held.update([w for w in worlds if w in pool][:max(1, round(0.10*len(pool)))])
    train = [r for r in eligible if r["source"]["world_seed"] not in held]
    validation = [r for r in eligible if r["source"]["world_seed"] in held]
    if {r["id"].split("/")[0] for r in train} != set(tasks):
        raise ValueError("World split would remove a task from training")
    random.Random(623).shuffle(train)
    random.Random(624).shuffle(validation)
    return train, validation, sorted(held)


def supervised_loss(model, processor, row, data, device):
    import torch
    from torch.nn import functional as F
    from training_batch import make_batch

    batch = make_batch(processor, [row], data)
    labels = batch.pop("labels")[0]
    target = labels[labels.ne(-100)]
    assert len(target) and labels[-len(target):].equal(target)
    batch = {k: (v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device))
             for k, v in batch.items()}
    # Only these logits can predict an assistant token. Projecting all ~3,000 prompt
    # positions into the 248k-token vocabulary wastes several GiB per decision.
    output = model(**batch, use_cache=False, logits_to_keep=len(target) + 1)
    logits = output.logits[0, :-1].float()
    assert len(logits) == len(target)
    losses = F.cross_entropy(logits, target.to(device), reduction="none")
    answer = processor.tokenizer.decode(target.tolist(), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    action_pos = answer.index("<|action_start|>")
    offsets = processor.tokenizer(answer, return_offsets_mapping=True, add_special_tokens=False)
    if offsets.input_ids != target.tolist():
        raise ValueError(f"Cannot align action-token metrics in {row['id']}")
    action_mask = torch.tensor([end > action_pos for _, end in offsets.offset_mapping], device=device)
    return losses.mean(), losses[action_mask].mean(), int(target.numel())


def save_adapter(model, folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    path = folder / "adapter_config.json"
    setup = json.loads(path.read_text())
    setup.update(base_model_name_or_path=MODEL_ID, revision=REVISION)
    path.write_text(json.dumps(setup, indent=2))
    (folder / "pilot.json").write_text(json.dumps(config, indent=2))


def greedy_check(model, processor, rows, data, device):
    import copy
    import torch
    from PIL import Image
    from mcu.native import gamescaling

    model.eval()
    results = []
    for row in rows:
        for guide_on in (True, False):
            messages = copy.deepcopy(row["messages"][:-1])
            blocks = messages[-1]["content"]
            if not guide_on:
                intro, guide = blocks[0]["text"].split("\nTask guidance (apply only when supported by the current view):\n", 1)
                _, history = guide.split("\nPreviously executed controls", 1)
                blocks[0]["text"] = intro + "\nPreviously executed controls" + history
            images = []
            for block in blocks:
                if block["type"] == "image":
                    with Image.open(data / block["path"]) as im:
                        images.append(im.convert("RGB"))
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            batch = processor(text=[text], images=images, return_tensors="pt").to(device)
            ends = processor.tokenizer("<|im_end|>", add_special_tokens=False).input_ids
            assert len(ends) == 1
            with torch.inference_mode():
                tokens = model.generate(**batch, do_sample=False, max_new_tokens=160, use_cache=True,
                                        eos_token_id=ends[0], pad_token_id=processor.tokenizer.pad_token_id)
            answer = processor.tokenizer.decode(tokens[0, batch.input_ids.shape[1]:], skip_special_tokens=False)
            actual = gamescaling(answer)
            expected = gamescaling(row["messages"][-1]["content"])
            assert expected.valid
            exact = actual.valid and not actual.dropped_keys and actual.ticks == expected.ticks
            results.append(dict(case=row["id"], guide=guide_on, valid=actual.valid and not actual.dropped_keys,
                                exact_controls=exact, answer=answer))
    return results


def boot(args):
    if args.archive:
        args.data.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(args.archive) as arc:
            arc.extractall(args.data)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from training_batch import make_batch

    train, validation, held = split_rows(args.data / "action-labels-train.jsonl")
    counts = lambda rows: dict(Counter(r["id"].split("/")[0] for r in rows))
    config = dict(model=MODEL_ID, revision=REVISION, rank=16, alpha=32, lr=1e-4, grad_accum=args.accum,
                  train_counts=counts(train), development_counts=counts(validation), development_worlds=held,
                  epochs=1, target="assistant explanation and native action", seed=623)
    emit("split", **config)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pilot.json").write_text(json.dumps(config, indent=2))
    torch.manual_seed(623)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    device = torch.device(args.device)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).to(device)
    model.config.use_cache = False
    adapter = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=TARGETS,
                                               bias="none", lora_dropout=0.0, task_type="CAUSAL_LM"))
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = [p for p in adapter.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params) == 16_819_200
    prepared = make_batch(processor, train[:1], args.data)
    emit("ready", parameters=sum(x.numel() for x in params), prompt_and_answer_tokens=int(prepared["input_ids"].shape[1]),
         device=str(device), torch=torch.__version__)
    optimizer = torch.optim.AdamW(params, lr=config["lr"], weight_decay=0.01)
    if args.smoke:
        sample = train[0]
        adapter.train()
        loss, _, _ = supervised_loss(adapter, processor, sample, args.data, device)
        loss.backward()
        if not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in params):
            raise ValueError("No adapter gradients")
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        adapter.eval()
        with torch.no_grad():
            after, _, _ = supervised_loss(adapter, processor, sample, args.data, device)
        save_adapter(adapter, args.output, config)
        emit("smoke", case=sample["id"], before=float(loss.detach()), after=after.item())
        return

    val_sample = []
    for task in sorted(config["development_counts"]):
        val_sample.extend([r for r in validation if r["id"].startswith(task + "/")][:8])
    def evaluate(rows):
        adapter.eval()
        result = []
        with torch.no_grad():
            for r in rows:
                v, action, _ = supervised_loss(adapter, processor, r, args.data, device)
                result.append([r["id"], v.item(), action.item()])
        return dict(rows=len(result), example_mean_loss=sum(x[1] for x in result)/len(result),
                    example_mean_action_loss=sum(x[2] for x in result)/len(result), per_case=result)
    metrics = {}
    clock = time.monotonic()
    metrics["base"] = evaluate(val_sample)
    emit("base_development", **{k:v for k,v in metrics["base"].items() if k!="per_case"})
    probe_rows = [r for task in sorted(config["development_counts"])
                  for r in [v for v in validation if v["id"].startswith(task + "/")][:2]]
    if args.check_generation:
        metrics["base_generation"] = greedy_check(adapter, processor, probe_rows, args.data, device)
        (args.output / "development.json").write_text(json.dumps(metrics, indent=2))
    adapter.train()
    steps = 0
    seen = 0
    for start in range(0,len(train),args.accum):
        group = train[start:start+args.accum]
        optimizer.zero_grad(set_to_none=True)
        values = []
        for r in group:
            loss, action, _ = supervised_loss(adapter, processor, r, args.data, device)
            (loss/len(group)).backward()
            values.append((loss.detach().item(),action.detach().item()))
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        seen += len(group)
        if steps <= 3 or steps % 5 == 0:
            emit("progress", step=steps, seen=seen, total=len(train), seconds=round(time.monotonic()-clock,1),
                 loss=sum(v[0] for v in values)/len(group), action_loss=sum(v[1] for v in values)/len(group),
                 allocated_gib=round(torch.cuda.max_memory_allocated()/2**30,2))
        if steps == 1 or steps % 30 == 0:
            save_adapter(adapter, args.checkpoints / f"step-{steps:04d}", {**config,"seen":seen,"step":steps})
        if time.monotonic()-clock >= args.training_seconds:
            break
    config.update(seen=seen,optimizer_steps=steps,finished_epoch=(seen==len(train)))
    save_adapter(adapter, args.output, config)
    metrics["adapter"] = evaluate(val_sample)
    if args.check_generation:
        metrics["adapter_generation"] = greedy_check(adapter, processor, probe_rows, args.data, device)
    (args.output / "development.json").write_text(json.dumps(metrics, indent=2))
    emit("finished", seen=seen, total=len(train), finished_epoch=config["finished_epoch"],
         **{k:v for k,v in metrics["adapter"].items() if k!="per_case"})


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base",type=Path,default=Path("/opt/ml/input/data/base"))
    ap.add_argument("--data",type=Path,default=Path("/tmp/minecraft-action-data"))
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--output",type=Path,default=Path("/opt/ml/model"))
    ap.add_argument("--checkpoints",type=Path,default=Path("/opt/ml/checkpoints"))
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--accum",type=int,default=8)
    ap.add_argument("--training-seconds",type=int,default=12100)
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--check-generation",action="store_true")
    args=ap.parse_args()
    boot(args)
