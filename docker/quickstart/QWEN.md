# Qwen2.5-VL-3B-Instruct inference deployment

For the Delta A40 environment with Qwen2.5-VL-3B, Qwen3.5-2B and Qwen3.5-4B, see the [Delta simulator, GUI and 16-frame rollout instructions](../../experiments/quickstart/delta/README.md).

Measured runtime evidence and limitations are recorded in [VALIDATION_QWEN.md](VALIDATION_QWEN.md).

This deployment follows the proposal's frozen **B0** condition: one current full-frame RGB observation (448×252), the task text, and the last two executed actions with padding validity. Greedy decoding produces the existing strict action format. The executor applies each decision for up to four simulator steps, with a maximum 600-step episode. Invalid outputs consume a wait; there are no scripted action corrections. Environment telemetry is used only by the evaluator, never supplied to the model.

The original checkpoint is not a Minecraft-trained BC adapter or the proposed effect-supervised M model. B1/B2/M require subsequent training. Development arenas and seed 42 are integration fixtures, not held-out benchmark results.

## Local environment

```bash
source /10623_GenAI/runtime/activate.sh
cd /10623_GenAI/Mine
python -m experiments.quickstart.download_qwen
```

Weights, processor/tokenizer files, license, and provenance are stored in `/10623_GenAI/models/Qwen2.5-VL-3B-Instruct`. The official Hugging Face revision is pinned in `qwen-assets.json`; weights are SHA-256 checked and small Git files are verified against their Git object hashes. Subsequent loads are local-only. Download size is about 7.52 GB; no model weights are embedded in the source build archive.

Use a new output directory for every invocation. A screenshot probe does not start a simulator:

```bash
python -m experiments.quickstart.qwen \
  --probe-image /10623_GenAI/datah/runs/vpt-smoke-001/initial.png \
  --output /10623_GenAI/datah/reports/qwen-probe-new
```

For a real Minecraft episode, stop any existing simulator worker first; the runtime uses an exclusive lock. Keep the existing noVNC desktop running.

```bash
python -m experiments.quickstart.qwen \
  --gui --hold-gui --task collect_dirt --seed 42 --steps 600 \
  --output /10623_GenAI/datah/runs/qwen-b0-new
```

Other available tasks are `collect_oak_logs` and `dig3_fill1`. Omit `--gui --hold-gui` for a finite headless run. The proposal GUI displays model actions, task, step count, generation status, and decision latency. It is an observation window; keyboard/mouse inputs are not mixed into B0 actions. GUI events continue to be processed while the model generates. The environment advances only when the executor submits an action. After task success or the step budget, `--hold-gui` retains the final frame until the window is closed or the process receives Ctrl+C/SIGTERM.

The RTX 4090 uses BF16 weights with PyTorch SDPA attention; other CUDA devices fall back to FP16 if BF16 is unsupported. No quantization or training is performed. `accelerate==1.6.0` is included alongside the existing `transformers==4.51.3` dependency pin.

The browser URL and VNC password are the same as the VPT desktop. The bottom-left xterm is a real server terminal; source the activation script there before running project commands.

## Outputs

All run data goes under `/10623_GenAI/datah`:

- `deployment.json`: model revision, parameter count, precision, device, and loading time.
- `progress.json`: latest generated decision, validity, latency, and PyTorch peak allocation.
- `episode/`: raw 448×252 PNG frames, decisions, four-step executions, primitive transitions, evaluation-only telemetry, metadata, and final outcome.
- `result.json`: final outcome and PyTorch peak allocation. A completed unsuccessful task is distinct from an infrastructure error.

These frames and logs provide a replayable record. Decision latency includes processor work and autoregressive generation; it is not comparable to a single VPT forward-pass time without accounting for the different output and execution cadence.

## Docker

The shared Dockerfile supports both VPT and Qwen. Select Qwen with an environment variable:

```bash
docker build --platform linux/amd64 -f docker/quickstart/Dockerfile \
  -t minestudio-quickstart:qwen .
docker run --rm --gpus all --shm-size=2g \
  --name minestudio-qwen \
  -p 127.0.0.1:6080:6080 \
  -v /10623_GenAI/datah:/datah \
  -v /10623_GenAI/models:/models \
  -e QUICKSTART_POLICY=qwen -e QWEN_TASK=collect_dirt -e DEMO_STEPS=600 \
  minestudio-quickstart:qwen
```

This mode downloads only the engine and Qwen assets, then launches noVNC and the B0 episode. The default without `QUICKSTART_POLICY=qwen` remains VPT 3x. Transfer or share the model directory to reuse weights on another server; use separate mutable simulator data directories for simultaneous runs.

The current node has no Docker daemon; local execution and source/configuration checks do not establish that the final container has built or run. The prepared tar.gz is a source build context, not a Docker image tar.
