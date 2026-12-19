# Greedy trajectory audit

A sequence difference can change a final integer, leave it unchanged, or make the answer impossible to parse. The audit keeps all three outcomes. It also counts correct answers lost and gained separately.

## Panel and paths

The synthetic English panel contains 96 arithmetic, 80 inventory and 80 schedule tasks with integer solutions. The generator uses seed 20261219 and an independent check of every answer. Each family includes a short and a long form, with and without the selected carry or borrow. No model score is used to select a task. See [the generation code](../benchmarks/cascade/prompts.py). The small development panel is excluded from all reported counts.

For each model, four unquantized paths decode greedily until the first end marker or 160 generated tokens. The reference uses a BF16 backbone and a single-row FP32 vocabulary projection. Native batch 1, native batch 8 A and native batch 8 B use BF16 projection. The smallest token ID wins an exact tie. There is no repetition penalty. The first two paths isolate a head change before the paths diverge. Comparing native batch 1 with native batch 8 changes the batch geometry. A and B keep each item's slot but replace all seven peers. The longest item sets the left-padding width. The comparison captures the combined change in peers and padding.

## Reproducing the counts

The installed CLI and auditor use the Python standard library. Supply one JSON object per line with exactly the fields of [Trace](../src/silent_traps/cascade.py). Include all four paths and all 256 three-digit IDs for each supplied model. A sequence includes its stop token but excludes trailing pads. Text is decoded without the final stop token. Each margin is the full-vocabulary top logit minus its runner-up at that step.

```sh
silent-traps cascade-audit traces.jsonl
python -m benchmarks.cascade.reduce results traces.jsonl
python -m benchmarks.cascade.figure results/summary.json figures
```

The figure additionally requires Matplotlib. The [collection function](../benchmarks/cascade/run.py) takes a preloaded local model, tokenizer, path, group, step guard and optional reference projection. Run it in evaluation and inference mode with TF32 disabled, on the two supplied input layouts. No inference dependencies are installed by the library.

The six path pairs are listed in canonical order. The first differing token uses a zero-based index. Censored or malformed final lines have a separate parse status and count as incorrect under strict accuracy. Exactly one final line of the form `Final Answer: <integer>` must end the decoded text. A changed integer requires valid parses on both sides. Net accuracy equals gains minus losses divided by 256. Gross changes add those counts. The margin table gives the number of still-aligned steps at risk as well as the number of first divergences in each bin. Batch grouping couples observations, so these are descriptive rates on a fixed synthetic panel.

Margin arrays use a common decimal exponent of −3. Every exported number round-trips to exactly the original floating-point value.
