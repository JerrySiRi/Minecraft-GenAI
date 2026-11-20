"""Read first/last complete records for a monotone-counter index; preserve ambiguous sources."""
import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inventory import ROOT, client, database

ITEMS = ("oak_log", "dirt")
STAT_KEYS = tuple(
    "minecraft." + kind + ":minecraft." + item
    for item in ITEMS
    for kind in ("mine_block", "pickup", "use_item", "drop")
)
PLAY = "minecraft.custom:minecraft.play_one_minute"


def edge(url, size, tail):
    for n in (4096, 16384, 65536, 262144, 1048576):
        amount = min(size, n)
        bounds = (size - amount, size - 1) if tail else (0, amount - 1)
        resp = client().get(
            url, headers={"Range": f"bytes={bounds[0]}-{bounds[1]}"}, timeout=(10, 35)
        )
        resp.raise_for_status()
        if resp.status_code != 206 or len(resp.content) != amount:
            raise ValueError("Invalid byte-range response")
        data = resp.content.strip()
        if b"\n" in data or amount == size:
            return json.loads(data.rsplit(b"\n", 1)[-1] if tail else data.split(b"\n", 1)[0])
    raise ValueError("JSON record larger than 1 MiB")


def extract(item):
    ident, source, size = item
    url = ROOT + "data/" + source + ".jsonl"
    try:
        a, b = edge(url, size, False), edge(url, size, True)
        sa, sb = a["stats"], b["stats"]
        v = [sb.get(k, 0) - sa.get(k, 0) for k in STAT_KEYS]
        t0, t1 = a["tick"], b["tick"]
        play0, play1 = sa.get(PLAY, 0), sb.get(PLAY, 0)
        server0, server1 = a["serverTick"], b["serverTick"]
        # A missing play clock, counter regression or epoch change needs a full scan.
        consistent = (
            t0 == 0
            and t1 >= 0
            and play1 > 0
            and play1 >= play0
            and server1 >= server0
            and min(v) >= 0
            and all(
                sb.get(k, 0) >= val
                for k, val in sa.items()
                if any(s in k for s in ("mine_block:", "pickup:", "use_item:", "drop:"))
            )
        )
        kind = "candidate" if any(v[i] > 0 for i in (0, 1, 4, 5, 6)) else "constant"
        if not consistent:
            kind = "uncertain"
        return (ident, kind, t0, t1, json.dumps(v), None)
    except Exception as exc:
        return (ident, "error", None, None, None, str(exc)[:300])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    db = database(args.out)
    db.execute(
        """CREATE TABLE IF NOT EXISTS boundaries(
        id INTEGER PRIMARY KEY, kind TEXT, first_tick INTEGER, last_tick INTEGER, deltas TEXT, error TEXT)"""
    )
    items = db.execute(
        """SELECT s.id,s.source,s.size FROM sources s LEFT JOIN boundaries b ON b.id=s.id
                         WHERE s.probe='available' AND (b.id IS NULL OR b.kind='error') ORDER BY s.id"""
    ).fetchall()
    print("Boundary scan", len(items), flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(extract, items), 1):
            db.execute("INSERT OR REPLACE INTO boundaries VALUES (?,?,?,?,?,?)", row)
            if i % 50 == 0:
                db.commit()
            if i % 2000 == 0:
                print("Boundaries", i, flush=True)
    db.commit()
    print(
        db.execute(
            "SELECT kind,count(*),round(sum(size)/1e9,2) FROM boundaries JOIN sources USING(id) GROUP BY kind"
        ).fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    main()
