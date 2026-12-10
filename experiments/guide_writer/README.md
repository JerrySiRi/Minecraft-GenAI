# Learning to write a guide from branch evidence

This offline appendix experiment asks whether seeing two different attempts helps a writer recommend an action that worked. We train a separate GameScaling-2B-S1 writer for this test. It sees the common starting view, the controls for each attempt and the resulting views. It learns to describe the evidence and give the player a short guide. The reader scores only the guide. The live benchmark uses the [dynamic rubric controller](../adaptive_guidance/controller.py).

## Training

Run from the repository root. The writer environment used Python 3.10, PyTorch 2.6.0 (CUDA 12.4), Transformers 5.14.1, PEFT 0.15.2 and Accelerate 1.6.0. Point `BASE` at the local GameScaling-2B-S1 model. Data, images, reader ratings and weights are external. Image paths in message blocks must resolve on the machine running the experiment.

```bash
python -m experiments.guide_writer.train --model "$BASE" --set "$WRITER_TRAIN" --out runs/writer
```

`WRITER_TRAIN` is a JSON array. Each row has a unique `id`, `split="train"`, an `objective` (task family), a `scene` (world seed), one multimodal conversation in `views[0]`, an `evidence` note and a player-facing `target`. The recorded run used 225 rows across 17 tasks, three epochs, a language-only LoRA of rank 16 and alpha 32, and AdamW at 8e-5. Both the evidence and guide contribute to the loss. The frozen image encoder runs once per example and its features are reused each epoch.

## Comparing one and two attempts

```bash
python -m experiments.guide_writer.prepare_comparison "$WRITER_CASES" runs/writer-inputs.json
python -m experiments.guide_writer.predict --model "$BASE" --checkpoint runs/writer \
  --inputs runs/writer-inputs.json --out runs/writer-predictions.json
python -m experiments.guide_writer.score --keys "$OUTCOMES" --train "$WRITER_TRAIN" \
  --predictions runs/writer-predictions.json --reader-cache "$RATINGS"
```

1. **Show the attempts.** Each row in `WRITER_CASES` holds an `id` and the original two-trial `messages`. The six views show A or B alone, A or B twice, or both attempts in either order. The world, objective and starting image stay fixed. [Input construction](prepare_comparison.py)
2. **Generate one guide per view.** The writer uses greedy decoding and up to 192 new tokens, with the report’s native response format. [Response format](writer_format.py)
3. **Read the recommendation.** GPT-6.1 Terra saw the task, two option descriptions, and the player-facing guide. It classified which option the guide favored. To export exactly those blinded inputs, replace `--reader-cache "$RATINGS"` with `--export-questions questions.json`. The saved ratings used by the scorer are one `<hash>.json` per distinct question with `payload` (the exported input) and `choice` (A, B, either, neither, conditional, or unclear). [Original reader prompt](reader_prompt.txt)
4. **Check against Minecraft.** `OUTCOMES` maps each original case ID to `task`, `family`, `world`, two ordered `choices`, their `controls` descriptions and two observed `success` booleans. Invalid responses count as misses. The scorer prints separate rates for familiar and unseen task families. [Scoring](score.py)

The report used 146 task/world cases across eight held-out seeds. Each condition has 292 responses because each case contributes two orderings or two individual attempts. The one-attempt, repeated-attempt and two-distinct-attempt conditions matched the simulator outcomes on 160, 167 and 200 responses respectively. These are offline recommendation scores.
