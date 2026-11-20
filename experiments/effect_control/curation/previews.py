"""Build bounded local 20 Hz previews and record decoded frame counts for alignment checks."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inventory import ROOT, client
from range_io import ranges


def convert(entry):
    ident, source, directory, executable = entry
    output = directory / f"{ident:02}.mp4"
    meta = output.with_suffix(".json")
    if output.exists() and meta.exists():
        saved = json.loads(meta.read_bytes())
        if saved["source"] == source and output.stat().st_size == saved["bytes"]:
            return saved
    url = ROOT + "data/" + source + ".mp4"
    temp = output.with_suffix(".partial.mp4")
    command = [
        executable,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "info",
        "-threads",
        "2",
        "-i",
        "SOURCE",
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "scale=384:-2,setsar=1,settb=1/20,setpts=N",
        "-r",
        "20",
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "29",
        "-maxrate",
        "180k",
        "-bufsize",
        "360k",
        "-g",
        "40",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-nostats",
        "-progress",
        "pipe:1",
        str(temp),
    ]
    last = ""
    for attempt in range(3):
        try:
            head = client().head(url, timeout=20)
            head.raise_for_status()
            size = int(head.headers["Content-Length"])
            with tempfile.TemporaryDirectory(prefix="decode-", dir=directory) as cache:
                local = Path(cache) / "source.mp4"
                with local.open("wb") as f:
                    for chunk in ranges(url, size, head.headers.get("ETag")):
                        f.write(chunk)
                command[command.index("-i") + 1] = str(local)
                result = subprocess.run(command, capture_output=True, timeout=240)
            log = result.stderr.decode(errors="replace")
            frames = re.findall(rb"(?m)^frame=(\d+)\s*$", result.stdout)
            if result.returncode or not frames or "progress=end" not in result.stdout.decode():
                raise ValueError(log[-800:])
            before_encode = log.split("Stream mapping:")[0]
            rate = re.search(r"Video:.*?\b([\d.]+) fps", before_encode)
            if not rate:
                raise ValueError("Source frame rate unavailable")
            saved = {
                "id": ident,
                "source": source,
                "video_url": url,
                "preview_url": "media/" + output.name,
                "source_fps": float(rate[1]),
                "frames": int(frames[-1]),
                "bytes": temp.stat().st_size,
            }
            temp.replace(output)
            meta.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
            return saved
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            last = str(exc)
            temp.unlink(missing_ok=True)
    return {"id": ident, "source": source, "error": last}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("Provide --ffmpeg or add FFmpeg to PATH.")
    directory = args.out / "media"
    directory.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.manifest.read_bytes())["sources"]
    tasks = [(i, r["source"], directory, args.ffmpeg) for i, r in enumerate(entries, 1)]
    with ThreadPoolExecutor(2) as pool:
        rows = []
        for record in pool.map(convert, tasks):
            rows.append(record)
            print(
                "Preview", record["id"], record.get("frames", record.get("error", "")), flush=True
            )
    (args.out / "media.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    if any("error" in row for row in rows):
        raise SystemExit("Preview download or decoding failed")


if __name__ == "__main__":
    main()
