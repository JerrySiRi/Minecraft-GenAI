"""Inventory the complete, pinned OpenAI contractor snapshots and probe action availability."""
import argparse
import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = "https://openaipublic.blob.core.windows.net/minecraft-rl/"
SNAPSHOTS = {"7xx": "all_7xx_Apr_6.json", "8xx": "all_8xx_Jun_29.json"}
LOCAL = threading.local()


def client():
    if not hasattr(LOCAL, "http"):
        LOCAL.http = requests.Session()
        LOCAL.http.headers.update({"User-Agent": "MineStudio-course-dataset-curation/1.0"})
    return LOCAL.http


def group_of(source):
    return source.split("/", 1)[1].rsplit("-", 2)[0]


def split_of(group):
    return "val" if int(hashlib.sha256(group.encode()).hexdigest()[:12], 16) % 5 == 0 else "train"


def database(root):
    db = sqlite3.connect(root / "inventory.sqlite", timeout=90)
    db.execute("PRAGMA busy_timeout=90000")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute(
        """CREATE TABLE IF NOT EXISTS sources(
      id INTEGER PRIMARY KEY, source TEXT NOT NULL UNIQUE, batch TEXT NOT NULL,
      source_group TEXT NOT NULL, split TEXT NOT NULL, probe TEXT, size INTEGER,
      etag TEXT, error TEXT)"""
    )
    return db


def seed(root, db):
    for batch, filename in SNAPSHOTS.items():
        path = root / filename
        if not path.exists():
            response = client().get(ROOT + "snapshots/" + filename, timeout=40)
            response.raise_for_status()
            doc = response.json()
            assert all(k.startswith("data/") and k.endswith(".mp4") for k in doc["relpaths"])
            path.write_bytes(response.content)
        doc = json.loads(path.read_bytes())
        for rel in doc["relpaths"]:
            source = rel.removeprefix("data/").removesuffix(".mp4")
            group = group_of(source)
            db.execute(
                "INSERT OR IGNORE INTO sources(source,batch,source_group,split) VALUES (?,?,?,?)",
                (source, batch, group, split_of(group)),
            )
        db.commit()
    expected = {
        k: len(json.loads((root / s).read_bytes())["relpaths"]) for k, s in SNAPSHOTS.items()
    }
    assert dict(db.execute("SELECT batch,count(*) FROM sources GROUP BY batch")) == expected


def probe(item):
    ident, source = item
    url = ROOT + "data/" + source + ".jsonl"
    error = ""
    for attempt in range(4):
        try:
            resp = client().head(url, timeout=(10, 22))
            if resp.status_code == 404:
                return ("missing", None, None, "HTTP 404", ident)
            resp.raise_for_status()
            size = int(resp.headers["Content-Length"])
            return ("available", size, resp.headers.get("ETag"), None, ident)
        except (requests.RequestException, KeyError, ValueError) as exc:
            error = str(exc)[:450]
            time.sleep(0.5 * 2**attempt)
    return ("error", None, None, error, ident)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    db = database(args.out)
    seed(args.out, db)
    items = db.execute(
        "SELECT id,source FROM sources WHERE probe IS NULL OR probe='error'"
    ).fetchall()
    print(f"Inventory ready; probing {len(items)} action sidecars", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, record in enumerate(pool.map(probe, items), 1):
            db.execute("UPDATE sources SET probe=?,size=?,etag=?,error=? WHERE id=?", record)
            if i % 50 == 0:
                db.commit()
            if i % 1000 == 0:
                print("probed", i, flush=True)
    db.commit()
    print(
        db.execute(
            "SELECT batch,probe,count(*),sum(size) FROM sources GROUP BY batch,probe"
        ).fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    main()
