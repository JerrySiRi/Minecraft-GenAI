"""Verify recorded scenes and recompute scores from all 300 native steps."""
import argparse
import json
from pathlib import Path
import re
import sys

from ..mcu_subset_protocol import VERSION, DeathTracker, EventScorer, seed_for

MODEL = "gamescaling-2b-s1"
REVISION = "bac02003713b7f800e03780404108f7d1b72472b"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_evidence(evidence, row, archive):
    result = read(evidence / "result.json")
    scene, task = row["scene_id"], row["task"]
    assert result["status"] == "completed" and result["scene_id"] == scene and result["task_id"] == task
    assert result["model"] == MODEL and result["revision"] == REVISION and result["version"] == VERSION
    assert result["policy_seed"] == seed_for("policy", task, row["index"], MODEL)
    assert result["world_seed"] == read(archive / "scenes" / scene / "scene.json")["world_seed"]
    assert result["steps"] == 300 and result["decisions"] == 75
    assert read(evidence / "scene_match.json")["matched"] is True
    assert (evidence / "trajectory.mp4").stat().st_size > 0
    decisions = [json.loads(line) for line in (evidence / "decisions.jsonl").read_text().splitlines()]
    assert [r["from_step"] for r in decisions] == list(range(0, 300, 4))
    assert all(len(r["actions"]) == 4 for r in decisions)
    assert sum(not r["valid"] for r in decisions) == result["invalid_generations"] < 75
    initial = read(evidence / "initial_telemetry.json")
    scorer, deaths = EventScorer(task, initial), DeathTracker(initial)
    step = 0
    with (evidence / "telemetry.jsonl").open(encoding="utf-8") as f:
        for step, line in enumerate(f, 1):
            logged = json.loads(line)
            assert step == logged["step"]
            _, respawn = deaths.update(logged["info"])
            score = scorer.update(logged["info"], step, respawn=respawn)
            assert score == logged["score"], (scene, step)
    assert step == 300 and score == result["score"] and result["success"] is score["success"]
    assert result["deaths"] == deaths.total
    return result


def verify_episode(folder, row, archive):
    summary = read(folder / "summary.json")
    assert summary["status"] == "completed"
    attempt = summary["attempts"][summary["selected_attempt"]]
    result = verify_evidence(folder / attempt["directory"] / "episode", row, archive)
    assert result == attempt["worker_result"]
    return result


def verify_decoder(evidence):
    import numpy as np
    sys.path.insert(0, str(Path(__file__).with_name("vendor")))
    from action_mapping import GuiActionTokenizer
    from ..mcu_gamescaling_smoke import PACKET, NOOP
    codec = GuiActionTokenizer(yaw_scale=.192, pitch_scale=.108, resample_substeps=True)
    count = 0
    for line in (evidence / "decisions.jsonl").read_text().splitlines():
        record = json.loads(line)
        generation = re.sub(r"^<think>\s*</think>\s*", "", record["generation"].strip(), count=1)
        valid = PACKET.fullmatch(generation) is not None
        assert valid == record["valid"]
        actions = codec.decode(generation if valid else NOOP)
        assert len(actions) == len(record["actions"]) == 4
        for actual, expected in zip(actions, record["actions"]):
            assert actual.keys() == expected.keys()
            for key in actual:
                np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-6)
        count += 4
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--check-decoder", action="store_true")
    args = parser.parse_args()
    rows = []
    actions = 0
    for folder in sorted(args.reference.iterdir()):
        if (folder / "episode/result.json").exists():
            row = read(args.archive / "manifest" / (folder.name + ".json"))
            rows.append(verify_evidence(folder / "episode", row, args.archive))
            if args.check_decoder:
                actions += verify_decoder(folder / "episode")
    assert rows, "No reference episodes found"
    print(json.dumps({"verified_episodes":len(rows), "verified_steps":len(rows)*300, "verified_decoded_actions":actions,
                      "successes":sum(r["success"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
