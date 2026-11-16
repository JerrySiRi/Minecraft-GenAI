"""Convert a short real rollout to LMDB and verify RawDataset, DataLoader and VPT."""

import argparse
import io
import json
from pathlib import Path
import pickle

import av
import lmdb
import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    images = np.load(args.episode / "sample.npz")["images"]
    rows = json.loads((args.episode / "sample-actions.json").read_text())
    assert len(images) == len(rows) and len(rows) >= 32
    chunk_size = 32
    length = len(rows) // chunk_size * chunk_size
    actions = {key: np.array([row[key] for row in rows[:length]]) for key in rows[0]}
    metadata = {"__chunk_size__": chunk_size,
                "__chunk_infos__": [{"episode": "vpt-quick-run", "episode_idx": 0, "num_frames": length}],
                "__num_episodes__": 1, "__num_total_frames__": length}
    for modality in ("image", "action"):
        directory = args.output / modality / "part-000"
        directory.mkdir(parents=True)
        env = lmdb.open(str(directory), map_size=256*1024*1024)
        with env.begin(write=True) as txn:
            for key, value in metadata.items():
                txn.put(key.encode(), pickle.dumps(value))
            for start in range(0, length, chunk_size):
                if modality == "action":
                    value = pickle.dumps({k: v[start:start+chunk_size] for k, v in actions.items()})
                else:
                    buf = io.BytesIO()
                    with av.open(buf, "w", format="mp4") as video:
                        stream = video.add_stream("libx264", rate=20)
                        stream.width = stream.height = 128
                        stream.pix_fmt = "yuv420p"
                        for frame in images[start:start+chunk_size]:
                            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                                video.mux(packet)
                        for packet in stream.encode():
                            video.mux(packet)
                    value = buf.getvalue()
                txn.put(str((0, start)).encode(), value)
        env.close()
    from minestudio.data import RawDataset
    from minestudio.data.minecraft.callbacks import ImageKernelCallback, ActionKernelCallback
    from torch.utils.data import DataLoader
    from experiments.quickstart.run import load_policy
    dataset = RawDataset(dataset_dirs=[str(args.output)], win_len=16, split_ratio=1.0,
                         modal_kernel_callbacks=[ImageKernelCallback(frame_width=128, frame_height=128),
                                                 ActionKernelCallback(enable_prev_action=True, win_bias=1, read_bias=-1)])
    item = dataset[0]
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert tuple(batch["image"].shape) == (2, 16, 128, 128, 3)
    for key, expected in actions.items():
        np.testing.assert_array_equal(item["env_action"][key].numpy(), expected[:16])
    torch.set_num_threads(4)
    policy = load_policy(args.model)
    with torch.inference_mode():
        output, memory = policy.get_action({"image": batch["image"].to("cuda")}, None, input_shape="BT*")
    report = {"source": str(args.episode), "source_type": "real VPT rollout, not human demonstrations",
              "frames": length, "windows": len(dataset), "batch_shape": list(batch["image"].shape),
              "action_shapes": {k: list(v.shape) for k, v in output.items()},
              "action_alignment_verified": True, "keys": sorted(item),
              "note": "Single-episode smoke test; split_ratio=1.0 is not a training/evaluation split."}
    (args.output / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
