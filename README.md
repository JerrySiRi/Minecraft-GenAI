# Dynamic Rubric Guidance for Minecraft Visual Control

Course project for CMU 10-423/623/723 Generative AI, Fall 2026. This repository integrates our control harness, dynamic rubric guidance, action SFT, data preparation, and MCU evaluation on top of MineStudio. The [paper repository](https://github.com/JerrySiRi/10623-GenAI-Project) contains the report and figures.

**Start here:** [code map](#code-structure) · [setup and commands](docs/project/reproduction.md) · [external assets](docs/project/reproduction.md#external-assets) · [tests](#validation) · [code upload](#code-upload) · [branch provenance and scope](docs/project/code_integration.md).

## Code structure

| Directory | Purpose | Important entry points |
| --- | --- | --- |
| [`experiments/adaptive_guidance/`](experiments/adaptive_guidance/) | Our dynamic guidance method: five rubric axes, trajectory updates (opt1), isolated branch updates (opt2), synchronous/asynchronous scheduling | [MCU runner](experiments/adaptive_guidance/mcu.py), [controller](experiments/adaptive_guidance/controller.py), [async publication](experiments/adaptive_guidance/async_controller.py), [branch workers](experiments/adaptive_guidance/mcu_branches.py), [stable rules](experiments/adaptive_guidance/stable.py), [analysis](experiments/adaptive_guidance/analyze.py) |
| [`experiments/frozen_guidance/`](experiments/frozen_guidance/) | Shared frozen-policy inference, native controls, rollout recording, and exploration/deployment comparisons | [inference server and priority queue](experiments/frozen_guidance/backend.py), [native decoder](experiments/frozen_guidance/native.py), [rollout](experiments/frozen_guidance/rollout.py), [paired evaluation](experiments/frozen_guidance/paired.py) |
| [`experiments/effect_control/action_sft/`](experiments/effect_control/action_sft/) | GameScaling language-layer LoRA training and assistant-only supervision | [training guide](experiments/effect_control/action_sft/README.md), [trainer](experiments/effect_control/action_sft/train_actions.py), [batch/loss masks](experiments/effect_control/action_sft/training_batch.py), [recorded training configuration](experiments/effect_control/action_sft/pilot.json), [MCU adapter](experiments/effect_control/action_sft/mcu/) |
| [`experiments/effect_control/preprocessing/`](experiments/effect_control/preprocessing/) | Build, validate, and sample temporal observation/action datasets | [guide](experiments/effect_control/preprocessing/README.md), [dataset/CLI](experiments/effect_control/preprocessing/dataset.py), [formatter](experiments/effect_control/preprocessing/formatter.py), [sample preview](experiments/effect_control/examples/format_training_sample.py) |
| [`experiments/effect_control/curation/`](experiments/effect_control/curation/) | Select task-relevant VPT windows and export reviewable examples | [filtering guide](experiments/effect_control/curation/README.md), [window filter](experiments/effect_control/curation/filter_windows.py), [exporter](experiments/effect_control/curation/export_sample.py) |
| [`experiments/effect_control/replication/`](experiments/effect_control/replication/) | Five-task MCU scenes, restoration, event scoring, and batch evaluation | [scene construction](experiments/effect_control/replication/mcu_subset_scene.py), [protocol/scorer](experiments/effect_control/replication/mcu_subset_protocol.py), [task YAMLs](experiments/effect_control/replication/mcu_tasks/), [GameScaling runner](experiments/effect_control/replication/gamescaling/run.py), [episode verifier](experiments/effect_control/replication/gamescaling/verify.py) |
| [`benchmarks/mcu-guide-ablation/`](benchmarks/mcu-guide-ablation/) | Three-task, 75-case fixed-guide comparison: base/LoRA × no-guide/fixed-guide | [guide](benchmarks/mcu-guide-ablation/README.md), [case validation](benchmarks/mcu-guide-ablation/cases.py), [four-condition launcher](benchmarks/mcu-guide-ablation/run_four.sh), [inference](benchmarks/mcu-guide-ablation/mcu-sparse/inference_ablation.py), [paired summary](benchmarks/mcu-guide-ablation/mcu-sparse/paired.py) |
| [`experiments/effect_control/`](experiments/effect_control/) | Existing visual-control harness and interfaces | [integration contract](docs/project/algorithm_interface.md), [policy interfaces](experiments/effect_control/policies/), [executor](experiments/effect_control/executor.py), [history](experiments/effect_control/history.py), [episode runner](experiments/effect_control/evaluation/runner.py) |
| [`minestudio/`](minestudio/) | Upstream simulator, policy, training, and data library retained by the project | [simulator](minestudio/simulator/), [upstream README](README.minestudio.md), [license](LICENSE) |
| [`scripts/`](scripts/) | CPU validation and source-only submission packaging | [test command](scripts/check_code.sh), [package builder](scripts/package_submission.py) |

## Method and experiment scope

The rubric axes are **action history, aim, range, progress, and next action**. Opt1 revises guidance from the executed trajectory. Opt2 adds short trials in independently restored simulator worlds. The [async controller](experiments/adaptive_guidance/async_controller.py) publishes complete revisions at action boundaries and rejects stale candidates; the [inference queue](experiments/frozen_guidance/backend.py) prioritizes deployment actions.

The five-task evaluator covers wood, dirt, pigs, iron, and spiders. The separate fixed-guide ablation kit covers pigs, iron, and spiders at indices 101–125. These are different scene selections; the ablation kit is not the complete five-task table in the paper.

The integrated dynamic runner accepts a branch width of four, but the source branch's default is two. Its explicit `--approximate-pilot` flag acknowledges archive-plus-action replay rather than exact hidden-state cloning. The dynamic inference server loads a full checkpoint; it does not expose a PEFT adapter argument. LoRA training and fixed-guide LoRA evaluation have separate supported entry points. No single verified command in this repository reproduces every final paper column; see [reproduction boundaries](docs/project/code_integration.md#reproduction-boundaries).

## Setup and running

Use [the reproduction guide](docs/project/reproduction.md) for environment separation and copyable commands:

1. [Prepare simulator, model, and external assets](docs/project/reproduction.md#environment-setup).
2. [Run five-task baseline evaluation](docs/project/reproduction.md#baseline-evaluation).
3. [Run fixed-guide/LoRA comparisons](docs/project/reproduction.md#fixed-guide-and-lora-evaluation).
4. [Run dynamic rubric guidance](docs/project/reproduction.md#dynamic-guidance).
5. [Train the action LoRA](docs/project/reproduction.md#sft-training) or [prepare trajectory data](docs/project/reproduction.md#data-preparation).

Run commands from the repository root. Store downloaded assets and generated results outside tracked source directories, or in ignored directories. The simulator and model environments use different dependency versions; do not combine all requirement files into one environment.

The final report's [dense and sparse actor comparison](experiments/effect_control/action_sft/README.md#dense-and-sparse-actors-in-the-final-report) includes the 190-decision validation table. The appendix's [guide-writer experiment](experiments/guide_writer/README.md) compares advice after one attempt, a repeated attempt and two different attempts.

## Validation

The [CPU test script](scripts/check_code.sh) checks control contracts, preprocessing, curation, MCU scoring, guidance publication, and branch bookkeeping without downloading a model or launching Minecraft:

```bash
python3.10 -m venv .venv-code-checks
source .venv-code-checks/bin/activate
python -m pip install -r requirements-test.txt
bash scripts/check_code.sh
```

`torch` is used for CPU tensor tests; a CPU-only wheel is sufficient. FFmpeg and ffprobe enable video-fixture tests. One full MCU decoder test imports the simulator stack and is excluded by default; run `bash scripts/check_code.sh --with-simulator` in the prepared simulator environment to include it. Real GPU training and Minecraft episodes require the runtime and assets described above. Passing the CPU suite does not establish paper-level reproduction.

## Code upload

Course §2.6 requests code without data files. Generate an archive from the committed source:

```bash
python scripts/package_submission.py --output dist/Minecraft-GenAI-code.zip
```

The [packager](scripts/package_submission.py) includes tracked source, configuration, prompts, documentation, and licenses using an explicit extension/name allowlist. It excludes recordings, screenshots, videos, world archives, arrays, model weights, logs, caches, `.git`, and untracked files. `SUBMISSION.json` inside the ZIP records the source commit and file hashes. The ZIP also includes this packager, so it can be regenerated from a Git checkout.

Upload that ZIP to Phigrade's **Code Upload** slot as one group submission. Do not upload a filesystem ZIP of the working directory or the Git repository history. Necessary runtime assets are obtained separately; optional upstream binary resources are not included in the code-only archive.

## Attribution

Rui: method, harness, and rubric adaptation. Andrew: data preparation and LoRA training. Haoyang: benchmark construction and evaluation. These describe workstreams, not exclusive commit authorship. [Integration provenance](docs/project/code_integration.md) records the source branches and commits. MineStudio's [MIT license](LICENSE) and the [GameScaling decoder license](experiments/effect_control/replication/gamescaling/vendor/LICENSE.GameScaling) and [notice](experiments/effect_control/replication/gamescaling/vendor/NOTICE) are preserved.
