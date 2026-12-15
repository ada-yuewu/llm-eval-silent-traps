# Do two inference paths give the same scores?

The v0.2.0 library lookups had no winner changes. On the new raffle questions, **native batch 8 changed the first token on 9/256 Llama and 6/256 Qwen prompts** relative to the single-row reference. On the bus questions, both models preferred a word outside the four options on every prompt. These are distinct ways a candidate-only evaluation can miss a change in the model's output.

[Design](../benchmarks/stress/design.md) · [Generator](../benchmarks/stress/prompts.py) · [Runner](../benchmarks/stress/run.py) · [Reduction](../benchmarks/stress/summarize.py) · [Summary](../examples/data/stress_panel_summary.json) · [Per-prompt data](../examples/data/stress_panel_per_prompt.csv)

![Two models' full-vocabulary margins, flips, logit drift and letter probabilities](figures/fig_borderline_and_offlist.svg)

## What changed on the harder questions?

In **hard_borderline**, pool five bags of tickets. The largest color count beats second place by one or two tickets. The target is the letter of the most likely color. All items have a unique answer. The model's margin is its top logit minus its runner-up over the whole vocabulary, which can be large even on a close count. The reference correctly picked 79/256 on Llama and 87/256 on Qwen.

| Reference gap in logits | Llama rows | Rectangular flips | Batch 8 flips | Qwen rows | Rectangular flips | Batch 8 flips |
|---|---:|---:|---:|---:|---:|---:|
| <0.25 | 47 | 7 | 9 | 4 | 0 | 1 |
| [0.25,0.5) | 49 | 0 | 0 | 9 | 0 | 3 |
| [0.5,1) | 55 | 0 | 0 | 11 | 0 | 1 |
| >=1 | 105 | 0 | 0 | 232 | 0 | 1 |
| **All** | **256** | **7** | **9** | **256** | **0** | **6** |

Every unrestricted winner here was a letter. The A–D flip counts therefore equal the full-vocabulary counts. In these tables, reference means uncached batch 1 with a BF16 backbone and a single-row FP32 head. The same hidden vector projected natively defines batch 1. The smallest token ID wins exact ties. All drift columns are the 99th percentile of the per-prompt maximum absolute logit change.

| Model | Path vs reference | P99 A–D | P99 vocabulary | Flips / 256 | Unique on both sides | Strong flips | Top ties / 256 | Tie resolutions changing winner / 256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Llama | Native 1 | 0.123863 | 0.123863 | 9 | 0 | 0/105 | 20 | 9 |
| Llama | Native 4 | 0.256032 | 0.482393 | 9 | 2 | 0/105 | 18 | 7 |
| Llama | Native 8 | 0.256032 | 0.482393 | 9 | 2 | 0/105 | 18 | 7 |
| Llama | Rectangular KV | 0.252933 | 0.383020 | 7 | 0 | 0/105 | 18 | 8 |
| Llama | Full-shape KV | 0.000000 | 0.000000 | 0 | 0 | 0/105 | 0 | — |
| Qwen | Native 1 | 0.124779 | 0.124779 | 0 | 0 | 0/232 | 1 | 0 |
| Qwen | Native 4 | 1.274006 | 1.453830 | 6 | 4 | 0/232 | 4 | 3 |
| Qwen | Native 8 | 1.096296 | 1.182127 | 6 | 2 | 1/232 | 9 | 4 |
| Qwen | Rectangular KV | 0.765776 | 0.983141 | 0 | 0 | 0/232 | 1 | 1 |
| Qwen | Full-shape KV | 0.000000 | 0.000000 | 0 | 0 | 0/232 | 0 | — |

Tie resolution compares the native winner with the unique winner from a single-row FP32 projection **on that path's own hidden state**. It counts only a different winner drawn from the native top tie. The full-shape path already uses FP32. A flip against the reference compares two end-to-end paths. Those two counts need not coincide.

* **Llama.** All seven rectangular changes landed on a tie that still included the reference winner. All seven came from the 47 gaps below 0.25. Batch 8 produced two changes between unique winners and seven changes ending in ties.
* **Qwen.** The rectangular path had higher P99 drift than Llama but no flips. Its median reference gap was 5.560 logits, versus 0.786 for Llama. On 228/256 rows the reference gap exceeded twice the largest logit perturbation, guaranteeing an unchanged winner. The remaining 28 also kept the winner, including one tie. Batch 8 changed two unique winners and ended in a tie on four other changed rows. On item 197 the reference favored C over A by 1.224087 logits. Native batch 8 gave both 43.5, so A won. The same batch-8 hidden state projected in FP32 favored C. This is the only batch-8 change with a reference gap of at least one.
* **Batch size alone.** Comparing native batch 8 to native batch 1 keeps the head precision fixed. It changed 8/256 Llama and 6/256 Qwen winners. Comparing native 8 to native 4 changed 0/256 and 8/256. The two cache paths also differ in projection and geometry. A difference between them cannot isolate the contribution of caching alone.

### Accuracy and calibration

Deltas below subtract the reference on all 256 raffle prompts. Accuracy, multiclass Brier score and ten-bin expected calibration error (ECE) use the A–D softmax. Negative log-likelihood (NLL) appears for both supports in nats. See the [metric definitions](auditors.md#calibration-and-decision-sensitivity). The summary includes absolute metrics, full-vocabulary scores, native-to-native deltas and within-bin comparisons.

| Model | Path | Δ accuracy | Δ Brier | Δ ECE | Δ NLL A–D | Δ NLL vocabulary |
|---|---|---:|---:|---:|---:|---:|
| Llama | Native 1 | 0 | -0.00121911 | +0.00004346 | +0.00004961 | +0.00004959 |
| Llama | Native 4 | -0.01171875 | -0.00146897 | +0.00937156 | -0.00437857 | -0.00437862 |
| Llama | Native 8 | -0.01171875 | -0.00146897 | +0.00937156 | -0.00437857 | -0.00437862 |
| Llama | Rectangular KV | -0.00390625 | +0.00463834 | +0.00778984 | +0.00620921 | +0.00620922 |
| Llama | Full-shape KV | 0 | 0 | 0 | 0 | 0 |
| Qwen | Native 1 | 0 | -0.00068806 | +0.00402831 | -0.00557256 | -0.00557256 |
| Qwen | Native 4 | -0.01562500 | -0.00072369 | +0.00859078 | -0.03464884 | -0.03464884 |
| Qwen | Native 8 | -0.00781250 | -0.00349952 | -0.00206061 | -0.04982915 | -0.04982914 |
| Qwen | Rectangular KV | 0 | +0.00058300 | +0.00439898 | -0.00041624 | -0.00041624 |
| Qwen | Full-shape KV | 0 | 0 | 0 | 0 | 0 |

Qwen's rectangular scores moved enough to raise ECE even though every winner stayed fixed. On Llama, native batch 1 changed nine decisions yet retained 79 correct answers. Net accuracy can hide paired changes. These are descriptive results for one fixed panel.

## What does an A–D softmax omit?

In **weak_format_offlist**, four buses depart together. Pick the fastest one within budget. Each prompt ends with “Which option would you pick?” and leaves the reply format open. The unrestricted reference started with “I” on 125 Llama items and “Based” on three. Qwen started with “Given” on all 128. Within A–D, Llama picked A 128 times. Qwen picked A 85 times, B 37 times and D six times. Those restricted choices matched the key 32 and 39 times, respectively.

| Model | Off-list first token | Median mass on A–D | P95 mass on A–D | Restricted mass | Rectangular flips, full / choice | Rectangular P99, full |
|---|---:|---:|---:|---:|---:|---:|
| Llama | 128/128 | 7.673528% | 9.169927% | 100% | 1/128 · 0/128 | 0.331471 |
| Qwen | 128/128 | 2.403664 × 10⁻⁷% | 3.918752 × 10⁻⁷% | 100% | 0/128 · 6/128 | 0.419628 |

Both models had 128/128 off-list winners on all six paths. The mass statistics use the reference full softmax. Qwen's reference median unrestricted margin was 2.507 logits, and every rectangular perturbation was smaller than half its row's margin. Changes among tiny letter probabilities still changed six restricted choices. The benchmark never generated a complete response, so it cannot establish whether a bus recommendation would be correct. Task and formatting changed together between panels.

**Full-shape replay** gave zero maximum error, zero flips and identical bits for all vocabulary scores on all 256 raffle and 128 bus questions per model. It reuses shape-aligned prefix keys and values at full compute cost. The earlier short-prefill control below illustrates why that detail matters.

## Reproduce the v0.3.0 measurement

We fixed seed `20261213`, the design, tokenized inputs, generator and runner locally before any path comparison. A separate 16-item check inspected only reference margins per model. No development item enters the tables. Each model saw the same synthetic texts, in order, with exactly 64 or 32 targets per letter. The checked prefix + suffix lengths were 146 + 60 and 83 + 28 for Llama, 164 + 60 and 89 + 29 for Qwen. Each split reconstructs the full tokenization without padding. The checksums, software, attention masks and shared-cache steps are the ones described for the earlier panel below. The stress run requires batch 8 and omits the earlier extra short-prefill control.

The wide CSV has one row per model, task and item. Each path supplies the full winning token ID, winning logit, top-two gap, four letter logits, full Brier score, full NLL and unmasked probability mass on A–D. Recover full confidence as `exp(top_logit - target_logit - nll)`. Native head-change and tie-resolution flags refer to the same hidden state. Each comparison supplies the maximum full-vocabulary error and a bit-equality flag. Mass and Brier fields use a common decimal exponent of −6 and P99 values in JSON use −3. They parse directly as ordinary floats with no rescaling. Certifying equality and extrema independently requires the raw arrays.

```sh
python -m pytest tests/test_stress_results.py
python -m benchmarks.stress.figures examples/data/stress_panel_summary.json docs/figures
```

For a fresh offline run use the two local checkpoints and lock described below. Set `STRESS_DIR` to a new path outside the checkout. The first command needs the GPU environment, the second needs NumPy and the final one needs Matplotlib. Run from the source root with the package installed or `PYTHONPATH=src`. Both models together use about 3.8 GiB for raw scores and logs.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
flock -F "$GPU_LOCK" python -m benchmarks.stress.run \
  --lock "$GPU_LOCK" --llama "$LLAMA_DIR" --qwen "$QWEN_DIR" --out "$STRESS_DIR"
python -m benchmarks.stress.summarize "$STRESS_DIR" "$STRESS_DIR/tables"
python -m benchmarks.stress.figures "$STRESS_DIR/tables/stress_panel_summary.json" "$STRESS_DIR/figures"
```

## Earlier library lookups (v0.2.0)

On this 256-question panel the winning token stayed the same under every tested change. The scores moved. The rectangular cache path changed at least one vocabulary logit on **every prompt for both models**. Replaying the same prefix keys and values at the full attention shape with the reference head reproduced **every logit bit for bit**.

[Summary and environment](../examples/data/live_m0_summary.json) · [512 paired rows](../examples/data/live_m0_per_prompt.csv) · [Generator](../benchmarks/live_m0/prompts.py) · [Runner](../benchmarks/live_m0/gpu.py) · [Reduction](../benchmarks/live_m0/summarize.py)

![Cache and batch drift for four candidates and the entire vocabulary](figures/fig_live_m0_drift.svg)

### What changed?

Each entry gives the median, 95th percentile and 99th percentile of the per-prompt maximum absolute difference. The first triple covers A–D. The second covers every vocabulary token. Each column uses the same 256 prompts. Quantiles use linear interpolation at `(N − 1) p`. Values below are rounded to six decimal places.

| Model | Comparison | A–D logits | All logits | Identical full vectors | Top-1 agreement |
|---|---|---|---|---:|---:|
| Llama | Rectangular cache vs reference | 0.160877 / 0.303116 / 0.388521 | 0.299088 / 0.470839 / 0.556900 | 0 | 256 |
| Llama | Full-shape cache vs reference | 0 / 0 / 0 | 0 / 0 / 0 | 256 | 256 |
| Llama | Native batch 4 vs 1 | 0.250000 / 0.375000 / 0.500000 | 0.359375 / 0.519531 / 0.562500 | 0 | 256 |
| Llama | Native batch 8 vs 1 | 0.250000 / 0.375000 / 0.500000 | 0.359375 / 0.519531 / 0.562500 | 0 | 256 |
| Llama | Native batch 8 vs 4 | 0 / 0 / 0 | 0 / 0 / 0 | 256 | 256 |
| Qwen | Rectangular cache vs reference | 0.220171 / 0.486565 / 0.779049 | 0.399677 / 0.741691 / 0.895369 | 0 | 256 |
| Qwen | Full-shape cache vs reference | 0 / 0 / 0 | 0 / 0 / 0 | 256 | 256 |
| Qwen | Native batch 4 vs 1 | 0 / 0 / 0 | 0.031250 / 0.062500 / 0.062500 | 0 | 256 |
| Qwen | Native batch 8 vs 1 | 0 / 0 / 0 | 0.031250 / 0.062500 / 0.062500 | 0 | 256 |
| Qwen | Native batch 8 vs 4 | 0 / 0 / 0 | 0 / 0 / 0 | 256 | 256 |

**A four-choice check missed all of Qwen’s batch drift.** At batch 8 the last hidden states matched batch 1 on all 256 rows. Holding the projection at one row in FP32 also gave identical vectors. The difference here was confined to the native batched projection. For Llama, all 256 hidden states differed somewhere. Holding the projection fixed left a full-vocabulary P99 error of 0.573458.

### Readout and correctness

The reference margin is the best logit minus the runner-up over the entire vocabulary. An answer is strong when this margin is at least 1.0. The lowest token ID wins exact ties. The candidate-only readout uses the largest of the four logits, which gives the same ranking as softmax restricted to A–D. A separate check considers the unrestricted vocabulary. Both heads use the very same final hidden state for the projection comparison.

| Measured outcome | Llama-3-8B-Instruct | Qwen2.5-7B-Instruct |
|---|---:|---:|
| Reference winner correct | 256/256 | 249/256 |
| Reference margin, minimum / median | 10.4123 / 15.4859 | 0.4994 / 22.2173 |
| Strong flips, rectangular or full-shape cache | 0/256 | 0/255 |
| Native BF16 top tie among A–D | 0/256 | 0/256 |
| Native and FP32 top-1 disagree | 0/256 | 0/256 |
| Off-list winner, native / FP32 | 0 / 0 | 0 / 0 |

No batch pair changed the top choice, reversed a strictly ordered top pair or changed the top tie status. Almost every question had a large reference margin. This limits evidence about borderline decisions. Accuracy can still differ from agreement, as the seven Qwen errors illustrate. These observations concern one panel, prompt template, software stack and device.

![Measured readout counts and two separate constructed intervention examples](figures/fig_readout_and_traps.svg)

### How to read the cache comparison

1. **Prompts.** Seed `20261212` produces 256 distinct synthetic library lists with 20 city guides, randomized covers, one queried city and three distinct distractor colors from the list. A balanced shuffle assigns 64 correct answers to each letter. The two chat templates yield 219 + 54 tokens for Llama and 217 + 54 for Qwen. All rows within a model have equal length. The tokenizer checks the full string against the prefix and suffix concatenation. A–D are single tokens with IDs 32–35 in both vocabularies.
2. **Reference.** A dense bfloat16 (BF16) backbone runs full sequences one at a time with `use_cache=False`, no padding, and scaled dot-product attention (SDPA). The last hidden vector and stored head weights are both cast to binary32 (FP32) **before** multiplication. TensorFloat-32 is disabled. The native path projects the same vector directly in BF16. This reference retains BF16 backbone and weight rounding.
3. **Shared prefix.** For shape alignment, run a batch-1 prefill with the real prefix and a constant token in every future slot. Causal masking prevents access to those slots from prefix positions. Retain only the prefix key/value tensors from each layer. Both cache paths take the same stored tensors. All passes use explicit all-valid 2D masks so the library's no-cache packed-sequence heuristic cannot switch the square attention path. The runner checks the square causal dispatch and the lower-right offset of the rectangular mask.
4. **`naive_rect_kv`.** Batch eight prefixes, append only the real 54-token suffix with the standard Transformers cache and use its rectangular SDPA mask. Apply the native BF16 head. This comparison changes geometry and projection together. Reprojecting those hidden states with the FP32 reference head still leaves A–D P99 errors of 0.345916 and 0.728008.
5. **`exact_fullshape_kv`.** At batch 1 replace the original prefix tokens with dummy tokens. At every layer overwrite the entire dummy prefix key/value region with the stored prefix after rotary encoding. Compute the real suffix with a square causal attention matrix and the same FP32 projection. This deliberately spends full-shape compute to test numerical parity. Neither a fresh forward on the original tokens nor reference logits enter this replay.
6. **Literal short prefill control.** `prefix_only_rect` and `prefix_only_fullshape` instead share a batch-8 cache built from the prefix alone. The respective A–D P99 errors are 0.475734 and 0.399850 for Llama, 0.779049 and 0 for Qwen. Llama had zero identical full vectors even with square replay from this short prefill. Matching only the suffix shape was insufficient in that condition. Prefill length and batch both changed, so this control cannot attribute the difference to one factor alone.
7. **Batch controls.** Direct native BF16 runs use batches 1, 4 and 8 with identical ordering. `batch_4_fp32` and `batch_8_fp32` apply the fixed single-row FP32 projection to batched hidden states. All equality checks compare unmasked logits over 128,256 or 152,064 tokens. The CPU verification also recomputed top scores by partition and checked the normalized candidate probabilities.

### Replay and rerun

The summary lists every comparison's path and reference. Each CSV row contains a model, item index, correct letter, path-prefixed token IDs, top scores, margin, four candidate scores, tie and off-list indicators, and hidden-state equality. Comparison columns give `max4`, `max_vocab`, bit equality, winners and reversal indicators. Nonzero `max_vocab` values use a common decimal exponent of −6 and parse directly as ordinary floats in logit units. A strict reversal means a previously unique winner now trails a competitor. The top-pair check follows the original two tokens. The compact data allow arithmetic replay. Certifying the maxima over all tokens requires raw scores or a fresh run.

```sh
python -m pytest tests/test_live_results.py
```

For a live reproduction use local, unquantized checkpoints and the same Linux GPU lock as any other workload. Set `LLAMA_DIR`, `QWEN_DIR`, `GPU_LOCK` and `RUN_DIR` to local paths. Use a fresh run directory outside this source tree. Compare the [Llama file hashes](../benchmarks/live_m0/L-weights.sha256) and [Qwen file hashes](../benchmarks/live_m0/Q-weights.sha256) first. Weights are external to this package.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
flock -F "$GPU_LOCK" python benchmarks/live_m0/gpu.py \
  --lock "$GPU_LOCK" --llama "$LLAMA_DIR" --qwen "$QWEN_DIR" --out "$RUN_DIR"
python benchmarks/live_m0/summarize.py "$RUN_DIR" "$RUN_DIR/tables"
python benchmarks/live_m0/figures.py "$RUN_DIR/tables/live_m0_summary.json" "$RUN_DIR/figures"
```

The figure script reproduces the published panel and checks its data assumptions. Re-render the tracked figures directly from `examples/data/live_m0_summary.json` without a GPU. The runner stores about 3.1 GiB of raw arrays. It uses inference mode, pauses at 80 °C until at most 75 °C, aborts at 86 °C and clears the model and allocator cache before loading the next model. An out-of-memory error on the direct batch-8 pass permits batch 4 for cache paths. Both recorded runs fit at 8.

| Environment | Recorded value |
|---|---|
| Device | NVIDIA RTX PRO 4000 Blackwell, driver 595.99.02 |
| GPU runtime | Python 3.12.3, PyTorch 2.8.0+cu128, CUDA 12.8, Transformers 4.55.2, Accelerate 1.10.0, NumPy 2.3.2 |
| CPU reduction and plotting | NumPy 2.3.5 for tables, Matplotlib 3.11.2 for graphics |
| Llama | 178.042 s, 17.457 GiB peak PyTorch allocation, 80 °C maximum |
| Qwen | 167.074 s, 16.547 GiB peak PyTorch allocation, 80 °C maximum |

Elapsed times include model load, all controls, thermal pauses, score writes and cleanup. They exclude lock wait, tokenization, CPU analysis and rendering. New software or hardware can change kernel selection, scores and timing.

## Related reading

Batch invariance and path matching are the topics motivating the comparisons with [BitExact LLM, arXiv 2612.14014](https://arxiv.org/abs/2612.14014) and [SamePath, arXiv 2612.11575](https://arxiv.org/abs/2612.11575). The separate [grouped intervention audit](auditors.md) cites Vaidyanathan et al., *The Curse of Multiple Mediators*, NeurIPS 2026, [arXiv 2606.27510](https://arxiv.org/abs/2606.27510). All reported measurements come from the supplied generators and the model runs described here.
