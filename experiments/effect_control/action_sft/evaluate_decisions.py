"""Sample a response before exposing its target. Score that target after the generated explanation and after silence."""

import argparse
import gc
import hashlib
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile
from copy import deepcopy
from train_actions import WEIGHTS_SHA, supervised_loss
from training_batch import render_prompt, load_images, make_batch
from mcu.native import gamescaling
import torch
import transformers
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, StopStringCriteria
from peft import PeftModel

torch.set_num_threads(2)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8388608), b""):
            h.update(chunk)
    return h.hexdigest()


def setup(tmp, sparse, dense):
    with ZipFile(sparse) as z, ZipFile(dense) as d:
        rows = list(map(json.loads, z.open("development.jsonl")))
        ref = list(map(json.loads, d.open("development.jsonl")))
        assert len(rows) == len(ref) == len({r["id"] for r in rows}) == 190
        assert {x["source"]["world_seed"] for x in rows}.isdisjoint(
            r["source"]["world_seed"] for r in map(json.loads, z.open("train.jsonl"))
        )
        for r, b in zip(rows, ref):
            assert r["id"] == b["id"] and r["messages"][1:-1] == b["messages"][1:-1]
            assert (
                r["messages"][-1]["content"].partition("</think>")[2]
                == b["messages"][-1]["content"].partition("</think>")[2]
            )
            assert (
                r["assistant_prefill"] == "<think>\n"
                and r["guide"]
                and r["guide"] in r["messages"][1]["content"][0]["text"]
            )
            history = r["messages"][:-1]
            assert [m["role"] for m in history] == [
                "system",
                "user",
                "assistant",
                "user",
                "assistant",
                "user",
            ]
            pp = [
                p["path"]
                for m in history
                if isinstance(m["content"], list)
                for p in m["content"]
                if p["type"] == "image"
            ]
            assert len(pp) == 3
            for p in pp:
                loc = (tmp / p).resolve()
                assert tmp in loc.parents
                if not loc.exists():
                    z.extract(p, tmp)
    return rows


def load(base, folder):
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", local_files_only=True
    ).eval()
    if folder is not None:
        model = (
            PeftModel.from_pretrained(model, str(folder), is_trainable=False, local_files_only=True)
            .merge_and_unload()
            .eval()
        )
    return model


def button(ticks):
    return [[k for k in sorted(t) if k != "camera" and t[k]] for t in ticks]


def generate(model, proc, tmp, rows, seed, ends, stop):
    tk = proc.tokenizer
    histories = [r["messages"][:-1] for r in rows]
    texts = [render_prompt(proc, h, r["assistant_prefill"]) for h, r in zip(histories, rows)]
    imgs = [im for h in histories for im in load_images(h, tmp)]
    assert len(imgs) == 3 * len(rows)
    batch = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
    assert batch.attention_mask[:, -1].all()
    torch.manual_seed(seed)
    seq = model.generate(
        **batch,
        do_sample=True,
        temperature=0.9,
        top_p=0.99,
        top_k=0,
        max_new_tokens=128,
        use_cache=True,
        eos_token_id=ends,
        pad_token_id=tk.pad_token_id,
        stopping_criteria=stop,
    )
    replies = []
    for ids in seq[:, batch.input_ids.shape[1] :].cpu().tolist():
        while ids and ids[-1] == tk.pad_token_id:
            ids.pop()
        replies.append(
            (tk.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False), len(ids))
        )
    return replies


def reference_row(row, free):
    # Use only the text before the first closing tag. Never score the model's own predicted action as the label.
    r = deepcopy(row)
    label = r["messages"][-1]
    suffix = label["content"].partition("</think>")[2]
    assert suffix.startswith("\n\n<|action_start|>")
    label["content"] = "<think>\n" + free + "</think>" + suffix
    return r


def score(model, proc, tmp, row, reply, ntokens, check=False):
    raw, closed, tail = reply.partition("</think>")
    boundary = (
        bool(closed)
        and "<|action_start|>" not in raw
        and "<|action_end|>" not in raw
        and "<think>" not in raw
    )
    if not closed and reply.strip().startswith("<|action_start|>"):
        raw = ""
        boundary = True
    actual = gamescaling(reply)
    expected = gamescaling(row["messages"][-1]["content"])
    assert expected.valid and not expected.dropped_keys
    valid = bool(actual.valid and not actual.dropped_keys)
    rec = row["duration_ticks"]
    silentrow = reference_row(row, "")

    def nll(r):
        _, act, _ = supervised_loss(model, proc, r, tmp, "cuda")
        v = act.item()
        assert math.isfinite(v)
        return v

    no_text = nll(silentrow)
    spoken = bool(boundary and raw.strip())
    with_text = None
    if boundary:
        if not spoken:
            with_text = no_text
        else:
            r = reference_row(row, raw)
            if check:
                # Verify exact alignment of generated prefix and action target in the scoring input.
                m = r["messages"]
                rendered = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                prefix = render_prompt(proc, m[:-1], r["assistant_prefill"]) + raw + "</think>\n\n"
                assert rendered.startswith(prefix + "<|action_start|>") and prefix.count(
                    "<|action_start|>"
                ) == render_prompt(proc, m[:-1], r["assistant_prefill"]).count("<|action_start|>")
            with_text = nll(r)
    a, b = actual.ticks, expected.ticks
    return dict(
        id=row["id"],
        task=row["id"].split("/")[0],
        world=row["source"]["world_seed"],
        cue=row["reasoning_cue"],
        duration=rec,
        generated=reply,
        ntokens=ntokens,
        closed=bool(closed),
        usable_prefix=boundary,
        explained=spoken,
        valid=valid,
        error=actual.error,
        ignored=actual.dropped_keys,
        buttons=valid and button(a) == button(b),
        exact=valid and a == b,
        attack=valid and [t["attack"] for t in a] == [t["attack"] for t in b],
        observed_buttons=valid and button(a[:rec]) == button(b[:rec]),
        observed_exact=valid and a[:rec] == b[:rec],
        direct=no_text,
        generated_prefix_loss=with_text,
    )


def status(arm, records, elapsed):
    mean = statistics.mean
    ok = [r for r in records if r["generated_prefix_loss"] is not None]
    print(
        time.strftime("%H:%M:%S"),
        arm,
        len(records),
        {k: sum(x[k] for x in records) for k in ["valid", "explained", "buttons", "exact"]},
        "direct",
        round(mean(x["direct"] for x in records), 4),
        "free",
        round(mean(x["generated_prefix_loss"] for x in ok), 4) if ok else None,
        "wall",
        round(elapsed, 1),
        "peak_GiB",
        round(torch.cuda.max_memory_allocated() / 2**30, 2),
        flush=True,
    )


@torch.inference_mode()
def evaluate(tmp, args):
    print(
        time.strftime("%H:%M:%S"),
        "GPU",
        torch.cuda.get_device_name(),
        torch.__version__,
        transformers.__version__,
    )
    adapters = {"base": None, "dense": args.dense_adapter, "sparse": args.sparse_adapter}
    hashes = {"base": sha(args.base / "model.safetensors")}
    assert hashes["base"] == WEIGHTS_SHA
    for arm in ("dense", "sparse"):
        hashes[arm] = sha(adapters[arm] / "adapter_model.safetensors")
    proc = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    tk = proc.tokenizer
    tk.padding_side = "left"
    ends = [tk.eos_token_id]
    end = tk.encode("<|action_end|>", add_special_tokens=False)
    if len(end) == 1:
        ends.extend(end)
    stop = [StopStringCriteria(tk, ["<|action_end|>"])]
    rows = setup(tmp, args.sparse_data, args.dense_data)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(
        weights=hashes,
        batch=args.batch,
        seed=623,
        temperature=0.9,
        top_p=0.99,
        top_k=0,
        max_new_tokens=128,
        merged=True,
        ordered_ids=[r["id"] for r in rows],
        script=sha(Path(__file__)),
        dataset=sha(args.sparse_data),
    )
    meta = folder / "plan.json"
    if meta.exists():
        assert json.loads(meta.read_text()) == config
    else:
        meta.write_text(json.dumps(config, indent=2))
    for arm in args.arms:
        f = folder / (arm + ".jsonl")
        records = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        assert [x["id"] for x in records] == [r["id"] for r in rows[: len(records)]]
        if len(records) >= args.limit:
            continue
        assert len(records) % args.batch == 0
        model = load(args.base, adapters[arm])
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        print(time.strftime("%H:%M:%S"), "ready", arm)
        for i in range(len(records), args.limit, args.batch):
            chunk = rows[i : min(i + args.batch, args.limit)]
            seed = 623 + i
            replies = generate(model, proc, tmp, chunk, seed, ends, stop)
            vals = []
            for j, (r, (reply, n)) in enumerate(zip(chunk, replies, strict=True)):
                res = score(model, proc, tmp, r, reply, n, check=True)
                res.update(arm=arm, seed=seed, position=j)
                vals.append(res)
            records.extend(vals)
            pending = f.with_suffix(".tmp")
            pending.write_text("".join(json.dumps(v) + "\n" for v in records))
            pending.replace(f)
            status(arm, records, time.perf_counter() - begin)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--limit", type=int, default=190)
    for name in ("base", "dense-data", "sparse-data", "dense-adapter", "sparse-adapter", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--arms", nargs="+", choices=("dense", "sparse", "base"), default=["dense", "sparse", "base"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        args = p.parse_args()
        if not 1 <= args.limit <= 190 or args.batch < 1:
            p.error("Expected 1–190 decisions and a positive batch size")
        if args.limit < 190 and args.limit % args.batch:
            p.error("A partial run must end on a batch boundary to preserve the sampling seeds on resume")
        evaluate(Path(tmp), args)
