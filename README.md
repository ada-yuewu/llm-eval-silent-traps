# llm-eval-silent-traps

**Version 0.4.0** · Ten checks for language model evaluations. This typed Python 3.11+ library and CLI cover greedy decoding, calibration, paired scores, joint failures, intervention effects, training schedules and cache traces. No runtime dependencies.

**New in v0.4.0 · Greedy CoT cascades.** Across 256 tasks, swapping batch peers changed seven of Llama’s parsed final answers with **no change in accuracy**. Run `silent-traps cascade-audit examples/data/traces.jsonl` to inspect the first differing token, exact ties and changes in correctness.

[`audit_cascade`](src/silent_traps/cascade.py) · [Protocol](docs/cascade.md) · [Summary JSON](examples/data/summary.json) · [3,072 paired rows](examples/data/pairs.csv) · [2,048 traces](examples/data/traces.jsonl)

![First divergence, post-divergence outcomes, and strict correctness changes across head precision, batch size, and batch peers for Llama-3-8B and Qwen2.5-7B](docs/figures/fig_cot_cascade_drift.svg)

We ran the same 256 synthetic arithmetic, inventory and schedule tasks on Llama-3-8B-Instruct and Qwen2.5-7B-Instruct with dense BF16 backbones, greedy decoding and a 160-token limit. Across all six pairings of four inference paths, **14%–30%** of trajectories diverged. The figure shows three of those comparisons.

- **Output head, FP32 to BF16 at batch size 1.** Llama diverged on **57/256** tasks (22.3%) and Qwen on **52/256** (20.3%). All **109/109** first differences coincided with exact BF16 top-logit ties. Nine parsed Llama answers changed. Qwen gained five correct answers and lost one (+1.56 percentage points).
- **Batch peers, A to B at batch size 8.** Each prompt kept its slot while all seven peers changed. Llama diverged on **40/256** tasks (15.6%) and Qwen on **36/256** (14.1%). Across both models, we observed **76/435** divergences when left-padding width changed and **0/77** when it stayed fixed. Peer identity and padding varied together, so this comparison cannot isolate their causal effects.
- **Batch size, 1 to 8 A with a BF16 head.** Llama diverged on **59/256** tasks (23.0%) and Qwen on **60/256** (23.4%). Qwen lost six correct answers and gained two (−1.56 percentage points). Among the longest prompts in each batch, which needed no padding in either run, 12/32 Llama trajectories and 13/32 Qwen trajectories diverged.

These rates describe this fixed panel. A changed answer requires two valid parses. Strict accuracy counts an unparseable answer as incorrect.

## Which check fits the claim?

| Claim under review | Diagnostic | What to look for |
|---|---|---|
| Greedy CoT paths are deterministic across batching or head precision | [`audit_cascade`](src/silent_traps/cascade.py) | First diverging token, margin risk bins, exact ties, padding-width strata, parse loss and bidirectional correctness churn |
| Scores are stable across inference paths | [`audit_calibration`](src/silent_traps/calibration.py) | Full and restricted accuracy, flips by reference margin, calibration, log loss and off-list mass |
| A fix restored the broken items | [`audit_phantom_fix`](src/silent_traps/phantom_fix.py) | Original errors, recoveries, substitutions and newly induced errors |
| A group of components contributes additively | [`audit_gqa`](src/silent_traps/gqa_interference.py) | Paired directional contrasts, cluster intervals, ratio conventions and restoration discordance |
| Changing precision changed the answer | [`compare_readouts`](src/silent_traps/readout.py) | Exact top ties, changed winners, and how many changes any tie policy must preserve |
| Two interventions work together | [`audit_interaction`](src/silent_traps/interactions.py) | The same four cells on margin and win scales, plus a per-item additive prediction |
| An effect generalizes across training runs | [`audit_histories`](src/silent_traps/history.py) | Row and history resampling, individual history means, and the range after leaving one history out |
| A high score requires learning both rules | [`audit_shortcuts`](src/silent_traps/controls.py) | Best accuracy from using one rule throughout, and accuracy where the rules disagree |
| An intervention moves answers in the intended direction | [`audit_directions`](src/silent_traps/controls.py) | A common shift across matched conditions versus movement in opposite directions |
| The cached pass read the intended tokens | [`check_suffix` and `check_splice`](src/silent_traps/cache.py) | Logical positions, physical slots, last live token, and exact key and value bytes inside and outside the patch |

## Earlier findings

**How often does the first token change?** On 256 close raffle questions per model, rectangular cache replay changed **7 Llama winners and 0 Qwen winners** relative to the uncached single-row reference with a 32-bit output projection. All seven changes ended in a tie. Native batch 8 changed 9 and 6 winners respectively, including two switches between unique winners for each model. Full-shape replay matched every score on both new tasks.

![Reference margins and first-token flips on raffle questions, then off-list winners and letter mass on bus questions](docs/figures/fig_borderline_and_offlist.svg)

**What does a four-letter score leave out?** Both models started outside A–D on **128 of 128** naturally phrased bus questions. The median probability they assigned to the four letters combined was 7.674% for Llama and 0.000000240% for Qwen. A restricted softmax always assigns the set 100%. The benchmark scores only the next token. An opening word like “Given” leaves the eventual recommendation unknown.

[Live audit and methods](docs/live-model-audit.md) · [Calibration command](docs/auditors.md#calibration-and-decision-sensitivity) · [Stress results](examples/data/stress_panel_summary.json) · [768 paired rows](examples/data/stress_panel_per_prompt.csv) · [Frozen design](benchmarks/stress/design.md)

**Earlier library lookups (v0.2.0)** · On 256 synthetic library questions per model, Llama-3-8B-Instruct and Qwen2.5-7B-Instruct kept the same winning token under rectangular cache replay. Their 99th-percentile A–D logit errors reached **0.3885** and **0.7790**. Matching the full computation shape reproduced every vocabulary score exactly on both panels.

![P99 drift against top-1 agreement for two instruction-tuned models](docs/figures/fig_live_m0_drift.svg)

[Live model audit](docs/live-model-audit.md) · [CLI and estimands](docs/auditors.md) · [Summary JSON](examples/data/live_m0_summary.json) · [Per-prompt CSV](examples/data/live_m0_per_prompt.csv)

The audit covers batch sensitivity in the context of [BitExact LLM, 2612.14014](https://arxiv.org/abs/2612.14014) and [SamePath, 2612.11575](https://arxiv.org/abs/2612.11575). The grouped intervention check discusses Vaidyanathan et al., NeurIPS 2026, [The Curse of Multiple Mediators, 2606.27510](https://arxiv.org/abs/2606.27510).

**Earlier paired example** · An intervention improved the target margin on all 384 ordinary prompts. On the paired exception prompts the correct answer switched, but the intervention still moved the score toward the ordinary answer. Both target margins improved in **0 of 384 pairs**.

![The ordinary-answer margin rises by 9.67 logits on ordinary prompts and by 9.46 on exception prompts.](docs/figures/directions.svg)

[Read the technical note](docs/field-note.md) · [Inspect the data and assumptions](docs/data.md) · [Open the computed results](docs/results.json)

## Try it locally

From a source checkout with Python 3.11 or newer, run the following commands.

```sh
python -m pip install -e .
python -m silent_traps demo
silent-traps cascade-audit examples/data/traces.jsonl
python -m silent_traps phantom-fix examples/data/transitions.csv
python -m silent_traps gqa-audit examples/data/interventions.csv --welch
python -m silent_traps readout-audit examples/data/paired_scores.json
python -m silent_traps calibration-audit examples/data/calibration.json
python -m examples.reproduce --check
```

The cascade command reads recorded JSONL traces. Use `silent-traps cascade-audit path/to/traces.jsonl` for your own compatible file. The other four file commands use constructed CSV or JSON examples. All five print JSON reports. The final command checks the earlier report and three charts. Run `python -m pytest tests/test_live_results.py tests/test_stress_results.py` to replay the two earlier live audits. The GPU rerun is optional and uses separate [benchmark scripts](benchmarks).

The following **constructed example** isolates the effect of a decision threshold.

```python
from silent_traps import Margins, audit_interaction

row = Margins(base=-3, first=-1, second=-1, both=1)
report = audit_interaction([row])

assert report.margin_interaction == 0
assert report.decision_interaction == 1
assert report.additive_mismatches == 0
```

Each intervention adds two logits. Only the joint condition crosses zero. An interaction measured on binary wins can therefore be large under exactly additive scores.

## Bring paired observations

The next examples use constructed inputs. The [replay code](examples/analysis.py) shows how the same checks consume measured data.

```python
from silent_traps import (
    Observation,
    RuleCase,
    audit_directions,
    audit_histories,
    audit_shortcuts,
    compare_readouts,
)

# Put tokens in the same order for both projections.
ties = compare_readouts([([4.0, 4.0], [3.99, 4.01])])
assert ties.winner_changes == 1 and ties.minimum_changes == 0

# Compute the paired effect within each item before resampling.
panel = [
    Observation(h, item, effect)
    for h, effect in [("one", -1), ("two", 1)]
    for item in ["a", "b"]
]
assert audit_histories(panel).histories == 2

# Collapse identical comparisons by frequency.
easy = RuleCase(target="a", shortcut="a", alternate="a", count=9)
hard = RuleCase(target="b", shortcut="a", alternate="b")
assert audit_shortcuts([easy, hard]).shortcut_on_disagreements == 0

# Use the same answer axis for positive and negative perturbations.
bias = audit_directions([(1.0, 1.0)])
assert bias.directional_component == 0 and bias.common_component == 1
```

### Check the scorer before the score

```python
from silent_traps import check_suffix

# A left pad occupies a cache slot and contributes no logical token.
position = check_suffix(
    prefix_mask=[0, 1, 1],
    suffix_mask=[1, 1],
    attention_mask=[0, 1, 1, 1, 1],
    position_ids=[2, 3],
    cache_positions=[3, 4],
    readout_index=1,
)
assert position == 3
```

For a cache patch, pass a `KVSlot(position, key, value)` for each native position. Use immutable bytes or their digests. The [cache tests](tests/test_cache.py) exercise dense and compact donors and mutate keys and values individually.

## Evidence and limits

The [earlier fixtures](docs/data.md) contain selected archived measurements from controlled post-training tasks, plus one native cache layout. The [report](docs/results.json) separates `measured` diagnostics from `constructed` counterexamples. The cache faults are deliberately injected. The examples show how estimands can diverge in a particular setting. They do not estimate failure rates for other models or tasks.

The checks rely on correct pairing, a fixed candidate order, and a defensible choice of independent unit. They cannot recover missing precision, infer training lineage, or certify the causal interpretation of a score.

## Development

```sh
python -m pip install -e ".[dev]"
python -m pytest
python -m mypy
python -m ruff check .
python -m ruff format --check .
python -m examples.reproduce --check
```

After an intentional analysis change, use `python -m examples.reproduce --write` and inspect the resulting diff. The [data guide](docs/data.md) defines the estimands, file schemas and limits of replay.

## Authors & Contributions

- **Yue Wu** (Research Lead — Assistant Professor, School of Digital Economy and Management, Nanjing University; Ph.D. in Economics, B.S. in Mathematics): statistical estimands, auditing diagnostics, experimental design, and scientific framing.
- **Elias S. Wells** (Systems & Evaluation Engineering): library architecture, live GPU benchmark harness, automated verification, and packaging.
