# Adaptive rubric guidance

[Code map](../../README.md#code-structure) · [setup and MCU commands](../../docs/project/reproduction.md#dynamic-guidance) · [integration scope](../../docs/project/code_integration.md)

The method keeps five rubric dimensions fixed: **action history, aim, range, progress, and next action**. A frozen GameScaling actor uses the current rules. An online learner revises rules using task text, RGB observations, and executed controls. Evaluator counters are reserved for scoring and restoration checks.

## Implementation

| File | Responsibility |
| --- | --- |
| [controller.py](controller.py) | Rubric definitions, update triggers, versioning, revision budgets, and validation. |
| [stable.py](stable.py) | Conditional-rule profile selected by `--rubric-profile stable`; invalid candidates retain the previous rule. |
| [async_controller.py](async_controller.py) | Immutable input snapshots, one pending refresh, action-boundary publication, stale-result rejection, and cancellation. |
| [mcu.py](mcu.py) | Archived MCU deployment using the shared native-action worker and scorer. |
| [mcu_branches.py](mcu_branches.py) | Isolated archive restoration, executed-prefix replay, branch eligibility audit, trials, and evidence aggregation. |
| [learn.py](learn.py) | Initialize a rubric pool from existing exploration groups with provenance/overlap checks. |
| [run.py](run.py) | Shared scheduling arguments and the retained development-arena runner. Use `mcu.py` for archived benchmark scenes. |
| [analyze.py](analyze.py) | Compare generated episode records, publication diagnostics, success, and timing. |
| [shared backend](../frozen_guidance/backend.py) | One model instance and a queue prioritizing deployment requests over background inference. |

## Evidence and scheduling

- `--opt opt1` revises from the observed deployment trajectory. It is asynchronous by default; `--synchronous` blocks during updates.
- `--opt opt2 --approximate-pilot` also restores independent archived worlds and replays the deployment prefix before short trials. The deployed world is never reset by these workers. The flag acknowledges approximate reconstruction; it is still required by the implementation.
- Opt2 defaults to synchronous execution; use `--asynchronous` to overlap branches and deployment. Specify `--branch-width 4` explicitly for four branches (the inherited default is two).
- All eligible trials contribute evidence. Fewer than two eligible branches retains the old guide. A branch-only task success never counts as deployment success.
- `baseline` disables guidance, `fixed` initializes once, `periodic` uses tick intervals, `model` uses state/stall predictions, and `hybrid` combines triggers. For a strict fixed baseline, use synchronous initialization or a precomputed `--initial-guidance` pool.
- Actor requests have higher queue priority, but an in-flight generation cannot be preempted. Async execution overlaps simulator work and serialized inference; it does not provide parallel GPU model execution.

The stable profile validates rule form, not visual correctness. Archive replay does not establish exact hidden-state cloning. Preserve hashes, restoration failures, publication ages, rejected updates, and branch costs when reporting results. Version counts alone do not establish substantive text changes.

## Running and testing

Follow the [environment-specific commands](../../docs/project/reproduction.md#dynamic-guidance). Those examples expose four-branch and async flags; their budgets are illustrative, not a recovered complete final-paper configuration. The server currently accepts a full model checkpoint, not a separate LoRA adapter argument.

The repository [CPU test script](../../scripts/check_code.sh) includes [controller](test_controller.py), [async](test_async.py), [branch](test_branches.py), [MCU](test_mcu.py), and [rule-format](test_stable.py) tests. Historical development probes, generated reports, and episode data remain on source branches and are excluded from the submission.
