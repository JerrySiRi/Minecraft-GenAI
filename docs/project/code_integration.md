# Code integration provenance

The submission uses the remote `main` at `c11503ba698f4581ef9f2bdffbf43a22335cf4ab` as its baseline. The paper was checked against `JerrySiRi/10623-GenAI-Project` commit `33fb21bb946407b474b811aabd801d5f71ffc56c`. Integration was prepared on December 10, 2026.

## Source branches

| Branch | Source commit | Treatment |
| --- | --- | --- |
| `main` | `c11503b` | Retain existing control/harness functionality; remove sample media and standalone development probes. |
| `rubrics-adaptive-guidance` | `af3adaf` | Merge dynamic controllers, MCU branching, analysis, tests, inference queue, and rollout integration. Omit temporary reports and one-off probes. |
| `Haoyang/mcu-baseline-eval` | `a093fe1` | Included through the adaptive branch's ancestry. Keep common MCU workers, scoring, task definitions, pinned runtime configuration, and tests. |
| `Haoyang/mcu-guide-ablation-101-125` | `58e78d5` | Merge fixed-guide/base/LoRA launchers and protocol manifests. World ZIPs and recorded world metadata remain external. This head is newer than the paper appendix's `de515d7`. |
| `sft-guidance-pilot` | `fb578d8` | Merge actual trainer, batch masking, recorded hyperparameters, and inference adapter. Omit screenshot smoke fixtures and generated development results. |
| `dataset-preprocessing` | `5646b47` | Merge preprocessing and tests; reconcile continuous-angle/one-tick support with main's visual harness and generation interface. Omit the one-recording pilot manifest. |
| `codex/frozen-branch-guidance` | `c11503b` | Identical to the baseline main; no additional merge needed. |
| `codex/vpt-curation-samples` | `9f54164` | Curation files already present in main with identical content. Retain tools and input-selection configuration; remove generated example gallery/media/JSONL. |
| `oak-sft-examples` | `26eea1e` | Data-only examples omitted. Original examples and provenance remain on this branch, outside the code submission. |

Merged branch ancestry preserves authorship. Historical commits can still contain data; the submission ZIP exports only the selected source tree. No history rewrite is required.

## Retained historical names

`replication/mcu_pilot.py` provides engine checks, snapshots, and shared controls used by the current MCU runners. `mcu_gamescaling_smoke.py` is the hash-pinned deployed episode worker used by the baseline, ablation, and dynamic methods. Neither can be removed by filename matching. Similarly, `action_sft/pilot.json` records the completed 1,540-example training run (193 optimizer steps); it is configuration/provenance, not a dataset.

## Reproduction boundaries

- The five-task 250-scene baseline archive and the three-task 75-case ablation selection are distinct. The code keeps their original protocols; it does not manufacture a common 25-case subset or normalize measured outcomes into new observations.
- The dynamic method supports configurable `--branch-width`, including four, and synchronous/asynchronous execution. Its original examples used two branches. Branch reconstruction remains approximate, with audit checks preserved.
- The dynamic backend loads a complete local checkpoint through Transformers. It has no explicit LoRA adapter-loading flag. The SFT MCU adapter and fixed-guide ablation runner do load adapters, with different inference recipes. A merged checkpoint may be supplied to the dynamic server, but this integration has not validated that path or a combined five-task final-paper launch configuration.
- Training records pin base revision `e7d3a73...`; the baseline/ablation configuration pins `bac0200...`. Keep the recorded revisions and hashes for each workflow rather than silently substituting one for the other.
- The generic trajectory formatter does not directly produce the final trainer's reviewed conversation JSONL. Training uses the externally supplied `minecraft-action-sft.zip`; the schema and conversion boundary are explained in the training and preprocessing READMEs.
- Training/validation worlds are split in the trainer. Separation from the final benchmark worlds is not established by this integration.
- This consolidation changes packaging, documentation, and conflicting interfaces. It does not rerun GPU training or full Minecraft evaluations, and does not claim to verify the paper's success rates or timing.

Return to the [code map](../../README.md#code-structure) or [running instructions](reproduction.md).

## Consolidation validation

On the integration checkout, the CPU suite passed 151 tests and 57 subtests; the separate curation suite passed 6 tests. Eighteen video-fixture tests were skipped because FFmpeg/ffprobe were unavailable. One full MCU decoder test was excluded from the CPU selection because it imports the complete simulator stack; use `scripts/check_code.sh --with-simulator` in that environment. No live Minecraft episodes or GPU training were run.

Additional checks parsed the project Python sources, exercised six CLI entry points, validated 189 local documentation links, and checked all 75 ablation manifests. The four deployed baseline files and ablation launcher retain their pinned hashes. With no external worlds installed, the ablation listing correctly reports all 75 scenes as pending.
