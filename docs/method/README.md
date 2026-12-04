# Frozen Guidance Method

Start with [Method, reproduction, and current results](frozen_guidance.md) for a concise summary of the implementation and experiments.

The method explores alternative controls, asks a frozen model to assess their effects, and distills the evidence into natural-language guidance for single-trajectory deployment. No SFT is used. Current results are development pilots; exact shared-state restoration and held-out improvements remain unverified.

Related documentation:

- [Adaptive rubric guidance, asynchronous deployment, and MCU commands](../../experiments/adaptive_guidance/README.md)
- [Adaptive guidance measurements and limitations](../../experiments/adaptive_guidance/RESULTS.md)
- [Implementation and CLI reference](../../experiments/frozen_guidance/README.md)
- [Detailed experimental results](../../experiments/frozen_guidance/RESULTS.md)
- [Pinned models and upstream revisions](../../experiments/frozen_guidance/models.json)

On the experiment machine, weights are stored in `/10623_GenAI/models`, run artifacts in `/10623_GenAI/data`, and the detailed Chinese analysis in `/10623_GenAI/temp/process_reward_gpu_run_zh.md`. These local assets are separate from the Git repository.
