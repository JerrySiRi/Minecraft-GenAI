# Qwen inference validation

This is a development deployment of the proposal's frozen B0, not a trained B1/B2/M checkpoint or a held-out benchmark result.

## Checkpoint and runtime

- Official repository: `Qwen/Qwen2.5-VL-3B-Instruct`.
- Pinned revision: `66285546d2b821cf421d4f5eb2576359d3770cd3`.
- Local files: `/10623_GenAI/models/Qwen2.5-VL-3B-Instruct`.
- Every downloaded file passed its published SHA-256 or Git object hash check; `provenance.json` also records SHA-256 for all files.
- Loaded parameter count including vision components: 3,754,622,976.
- RTX 4090 24 GB, PyTorch 2.6.0+cu124, Transformers 4.51.3, Accelerate 1.6.0; BF16 weights, SDPA, greedy decoding, no adapter or quantization.
- `pip check`, Python compilation, shell syntax, and all 39 existing effect-control protocol/validation tests passed.

## Screenshot inference

One real Minecraft image from the completed VPT smoke run was resized to 448×252 and supplied to the existing B0 policy interface. The action history was initially padded and marked invalid, as prescribed by the protocol. No environment telemetry was included.

| Measurement | Value |
| --- | --- |
| Model loading | 22.94 seconds |
| First generation, including processing | 4.08 seconds |
| Input / generated tokens | 441 / 31 |
| Image patch grid | `[1, 18, 32]` |
| PyTorch peak allocated memory | 7,676,366,336 bytes, approximately 7.15 GiB |
| Output validation | Passed the existing strict action parser |

Output:

```text
action: move=forward; pitch=0; yaw=0; attack=0; use=0; jump=0; hotbar=none
```

This is a single first-generation measurement, not a latency distribution. The VPT GUI was still running during this probe. PyTorch allocation excludes some driver/context memory and does not equal total card occupancy.

Raw report: `/10623_GenAI/datah/reports/qwen-b0-probe-001/result.json`.
Proposal hash and deployment specification: `/10623_GenAI/datah/reports/qwen-proposal-deployment.json`.

## GUI integration

The initial attempt `qwen-b0-gui-001` failed before starting Minecraft because the new chat visibility option reached the base object's constructor. The option was made an explicit `MinecraftGUI` argument, and real window creation and frame drawing then passed with chat enabled and disabled. The failed attempt and its log are retained.

The new `qwen-b0-gui-002` deployment uses the existing `collect_dirt` development arena, seed 42, a 600-step budget, and the existing evaluator, history buffer, parser and four-step executor. The GUI only displays observations and decisions; it does not alter actions. Model generation runs on one worker thread while GUI events remain on the main thread. The policy receives no simulator steps while it is generating a decision.

The previous VPT 3x GUI was gracefully stopped at 4,686 steps and finalized its video, aligned sample, and result. The noVNC desktop remains on the same port and password.

Runtime evidence is stored under `/10623_GenAI/datah/runs/qwen-b0-gui-002`; decisions, transitions and evaluation records are under its `episode/` directory. The runtime log is `/10623_GenAI/datah/logs/qwen-b0-gui-002.log`.

The first 20 complete decisions (80 simulator steps) were checked against the recorded execution: all outputs parsed successfully, input contained exactly one current frame, four-step executions were contiguous, camera/button mapping matched the parsed action, and saved images were 448×252. Mean decision latency was 1.38 seconds, with a 1.27–2.08 second observed range. The GUI screenshot confirms the Qwen B0 title, live game frame, task, action and thinking status.

PyTorch peak allocation at this snapshot was 8,131,575,808 bytes (about 7.57 GiB); the whole-card `nvidia-smi` sample was 8,332 MiB (about 8.14 GiB), out of 24,564 MiB. The Qwen worker was the only GPU model process at this point. These are integration measurements, not training memory estimates.

The model repeatedly chose forward movement in this early segment; no task success is established by the checks. The 600-step demonstration continues after the validation snapshot and will retain its final frame when finished. Read the final `result.json` for the eventual task outcome rather than treating this snapshot as a completed evaluation.

Snapshot report: `/10623_GenAI/datah/reports/qwen-b0-live-validation.json`.
Screenshot: `/10623_GenAI/datah/screenshots/qwen-b0-gui.png`.

## Container scope

The Docker dependency lock now includes Accelerate. `QUICKSTART_POLICY=qwen` selects the pinned Qwen downloader and B0 GUI entry point; the existing VPT default is preserved. Data and model mounts remain `/datah` and `/models` respectively. No model weights or generated run data are included in the source build context. This node lacks Docker, so the final image has not been built or tested here.
