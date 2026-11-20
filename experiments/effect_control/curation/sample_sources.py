"""Choose disjoint, reproducible event strata from a snapshot inventory and stream only that sample."""
import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from scan import cache_file, scan


def rank(seed, value):
    return hashlib.sha256(f"{seed}/{value}".encode()).hexdigest()


def choose(database_path, seed, each):
    strata = defaultdict(list)
    with sqlite3.connect(database_path) as db:
        for source, batch, group, split, size, etag, deltas in db.execute(
            """
                SELECT source,batch,source_group,split,size,etag,deltas FROM sources JOIN boundaries USING(id)
                WHERE probe='available' AND kind IN ('candidate','constant') ORDER BY source"""
        ):
            oak, oak_pick, _, _, dirt, dirt_pick, dirt_use, _ = json.loads(deltas)
            flags = []
            if oak and oak_pick:
                flags.append("oak")
            if dirt and dirt_pick:
                flags.append("dirt")
            if dirt_use:
                flags.append("placement")
            if not flags and any((oak, oak_pick, dirt, dirt_pick)):
                continue
            stratum = (
                min(flags, key=lambda f: rank(seed, source + "/" + f)) if flags else "background"
            )
            strata[(batch, stratum)].append(
                dict(
                    source=source,
                    batch=batch,
                    group=group,
                    split=split,
                    size=size,
                    etag=etag,
                    stratum=stratum,
                )
            )
    chosen = []
    used = set()
    for key, entries in sorted(strata.items()):
        count = 0
        for rec in sorted(entries, key=lambda r: rank(seed, r["source"])):
            if rec["group"] in used:
                continue
            chosen.append(rec)
            used.add(rec["group"])
            count += 1
            if count == each:
                break
        if count != each:
            raise ValueError(f"Insufficient distinct sessions for {key}")
    return {
        "seed": seed,
        "per_stratum": each,
        "population": {"/".join(k): len(v) for k, v in sorted(strata.items())},
        "sources": chosen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--choose-from", type=Path)
    parser.add_argument("--per-stratum", type=int, default=3)
    parser.add_argument("--seed", default="20261119")
    args = parser.parse_args()
    if args.choose_from:
        selection = choose(args.choose_from, args.seed, args.per_stratum)
        args.manifest.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    selection = json.loads(args.manifest.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    pinned = args.out / "sample_sources.json"
    if pinned.exists() and json.loads(pinned.read_bytes()) != selection:
        raise ValueError("Output contains a different sample. Use a separate output directory.")
    pinned.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    state_path = args.out / "scan.json"
    state = json.loads(state_path.read_bytes()) if state_path.exists() else {}

    def run(pair):
        ident, r = pair
        cached = state.get(r["source"], {})
        if (
            cached.get("id") == ident
            and cached.get("status") == "ok"
            and (not cached.get("active") or cache_file(args.out, ident).exists())
        ):
            if not cached.get("active"):
                return r["source"], cached
            with np.load(cache_file(args.out, ident)) as records:
                if "interactions" in records.files and "gui" in records.files:
                    return r["source"], cached
        res = scan((ident, r["source"], r["size"], r["etag"], str(args.out)))
        return r["source"], dict(
            zip(("id", "status", "frames", "bytes", "active", "sha256", "error"), res)
        )

    with ThreadPoolExecutor(4) as pool:
        for source, record in pool.map(run, enumerate(selection["sources"], 1)):
            state[source] = record
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            tmp.replace(state_path)
            print(record["id"], source, record["status"], record["frames"], flush=True)
    if any(state[r["source"]]["status"] != "ok" for r in selection["sources"]):
        raise SystemExit("Some selected recordings are unavailable; see scan.json")


if __name__ == "__main__":
    main()
