"""Build the sparse comparison from the exact native dense-LoRA corpus."""

from collections import Counter
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tempfile import TemporaryDirectory
from os import link

REQUIRED = "Before the final action packet, briefly describe what you see and your next move inside <think>...</think>. After </think>, output only the action packet in the specified format."
EVENTS = {"ready to swing", "visible damage", "cracks", "visible drop", "aim correction"}


def write_sparse(dense_path, review_path, output_path):
    if output_path.resolve() in (dense_path.resolve(), review_path.resolve()):
        raise ValueError("The output path must differ from both inputs")
    counts = {}
    seen, worlds = set(), {}
    with (
        ZipFile(dense_path) as dense,
        ZipFile(review_path) as draft,
        ZipFile(output_path, "x", compression=ZIP_DEFLATED, compresslevel=2) as out,
    ):
        for name in dense.namelist():
            if not name.endswith(".jsonl"):
                out.writestr(name, dense.read(name))
        for split, size in (("train", 1540), ("development", 190)):
            key = split + ".jsonl"
            reviewed = {r["id"]: r for r in map(json.loads, draft.open(key))}
            rows, labels, worlds[split] = [], Counter(), set()
            for row in map(json.loads, dense.open(key)):
                rid = row["id"]
                assert rid not in seen and row["source"]["split"] == split
                seen.add(rid)
                worlds[split].add(row["source"]["world_seed"])
                messages = row["messages"]
                assert messages[0]["content"].endswith(REQUIRED)
                messages[0]["content"] = messages[0]["content"].removesuffix(REQUIRED).rstrip()
                target = messages[-1]["content"]
                prefix, end, action = target.partition("</think>")
                assert end and prefix.startswith("<think>\n") and action.startswith("\n\n<|action_start|>")
                item = reviewed.get(rid)
                cue = item["sparse_label"]["cue"] if item else "unclassified"
                # Only keep original dense explanations with a tagged visible event.
                # Pig edge examples and hand-rewritten explanations are never introduced.
                keep = cue in EVENTS or (cue == "reviewed" and item["messages"][-1]["content"] == target)
                if not keep:
                    messages[-1]["content"] = "<think>\n</think>" + action
                assert messages[-1]["content"].split("</think>")[-1] == action
                row["reasoning_cue"] = cue if keep else "silent"
                labels["explained" if keep else "silent"] += 1
                if keep:
                    labels[cue] += 1
                rows.append(row)
            assert len(rows) == size
            counts[split] = dict(total=size, **labels)
            out.writestr(key, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        assert not worlds["train"].intersection(worlds["development"])
    print(json.dumps(counts, indent=2))


def build(dense_path, review_path, output_path):
    # A failed check must never publish a partially written dataset.
    with TemporaryDirectory(dir=output_path.parent) as tmp:
        archive = Path(tmp) / "dataset.zip"
        write_sparse(dense_path, review_path, archive)
        link(archive, output_path)  # Atomic and refuses to overwrite an existing file.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path, help="Dense actor ZIP with prepared splits")
    parser.add_argument("reviews", type=Path, help="Reviewed event labels in the corresponding splits")
    parser.add_argument("output", type=Path, help="New sparse training ZIP")
    args = parser.parse_args()
    build(args.dense, args.reviews, args.output)
