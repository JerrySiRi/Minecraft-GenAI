# Sampled VPT trajectory filter

Open `output/vpt-sample/index.html` beside its `data`, `posters`, and `media` directories. Both sides play locally. The original-video link needs a network connection. The preview represents the recorded frames at a lower resolution; the training manifest points to the original 640×360 video.

## Reproduce the 24-source sample

Run from the MineStudio checkout using Python 3.10+, NumPy, requests and FFmpeg with libx264. Installing ujson is optional. The checked-in `sample_sources.json` pins the sources, session split, snapshot sizes and ETags. The following commands read only these sources. If FFmpeg is outside PATH, append `--ffmpeg "path/to/ffmpeg"` to both preview and export commands.

```sh
python experiments/effect_control/curation/sample_sources.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python experiments/effect_control/curation/previews.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python experiments/effect_control/curation/export_sample.py output/vpt-sample --manifest experiments/effect_control/curation/sample_sources.json
python -m unittest discover -s experiments/effect_control/curation -p "test_*.py"
```

The action reader streams each raw sidecar and stores compact columns only for sources with a target event. The preview builder temporarily holds up to two source videos, re-encodes them once and removes each temporary copy. Completed downloads and previews can be reused on a restart.

## Selection and counts

* The two official snapshot indexes contain 17,886 and 5,096 recordings. The fixed pilot was drawn from reachable, endpoint-readable sources. For each version, the four strata are an increase in both oak mining and pickup, an increase in both dirt mining and pickup, dirt use, and background. A source matching multiple positive strata is assigned once using the seeded SHA-256 rank. Three distinct session groups per stratum and version give 24 sources. The original session determines train/validation membership. This enriched sample is unsuitable for estimating population prevalence.
* Trainable targets require original action rows, a decoded 20 fps video with the same number of frames or one extra trailing frame, and three compatible consecutive four-tick actions. The row index supplies the original video frame index. The two earlier actions are history. Unsupported keys, GUI use, mid-window button changes, tick gaps, counter regressions and camera reconstruction errors above 1° on either axis at any tick are excluded. Camera control uses VPT's mouse scaling of 0.15° per unit and the project bins. Waits can appear in history.
* A mining event can contribute once to a matching pickup within 60 ticks. Recent placement, dropping, ambiguous pickups and competing dirt drops restrict the evidence. The source must show a recent attack and a target-item inventory gain. Nearby pairs in the same clean period form a clip, with up to 40 ticks of lead-in, a maximum of 600 ticks, and a cutoff at the fourth matched item. Collection clips may demonstrate one to three items. Event correspondence is an offline proxy, not an evaluation success certificate.
* A retained clip has at least one valid non-wait action target. Sample counts refer to unique four-tick targets per task/source/start, with their two preceding valid actions and chronological image references. Four-item evidence and collection subskills are both counted. Initial and final block states in the designated column are unavailable in these original VPT sidecars. Dirt use is shown as an excluded full-task candidate for dig-and-fill. Effect labels remain unset; these manifests provide action supervision.
* `train.jsonl` and `val.jsonl` contain the decisions, `clips.jsonl` contains the event evidence and exact boundaries, `coverage.jsonl` accounts for all sampled sources, and `excluded.jsonl` contains playable exclusion examples. Counts and train/validation subtotals are in `summary.json`. Before previews include up to 80 ticks of extra context on either side; end indices are exclusive.
* To draw a different sample from a previously prepared catalog, pass `--choose-from path/to/inventory.sqlite --seed SEED` with a new manifest path and output directory. The optional `inventory.py` and `boundaries.py` prepare that catalog from public snapshot indexes and HTTP range reads; reproducing this sample does not require those requests.
