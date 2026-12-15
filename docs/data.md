# What the fixtures measure

These files support **arithmetic replay** of selected diagnostics from controlled post-training experiments. The released rows contain scores, counts and token positions. They omit prompts, identities, checkpoints and training code. A replay can verify the calculations from the archived outputs. Repeating the model runs would require additional materials.

[Run the checks](../README.md#try-it-locally) · [Read the note](field-note.md) · [Inspect the code](../examples/analysis.py)

## Evidence boundaries

| File | Contents | Evidence |
|---|---|---|
| [readouts.csv](../examples/data/readouts.csv) | 4,096 matched rows, four logits per head | Archived final projections for one checkpoint |
| [margins.csv](../examples/data/margins.csv) | 1,536 rows, four intervention cells per row | Paired logit differences computed from archived candidate scores |
| [exposures.csv](../examples/data/exposures.csv) | 2,048 update records across 16 training branches | Recorded label schedule cross-checked against per-update training records |
| [layout.json](../examples/data/layout.json) | One prefix width, suffix width and position set | Native geometry only. The replay supplies synthetic keys, values and faults |

These are separate panels. Integer IDs are local to each file. The analyses are retrospective and the examples were selected for diagnostic value. They cannot provide prevalence estimates. A row count describes a denominator, which may include repeated items or shared training states.

## Two final projections

The [readout file](../examples/data/readouts.csv) covers a complete held-out panel at one adapter checkpoint of Llama 3 8B Instruct. Each row pairs the same final hidden state with two output projections.

- `native_0` through `native_3` are the native bfloat16 (BF16) output scores, widened for storage.
- `reference_0` through `reference_3` are scores recomputed from that hidden state and the stored output weights in float32 (FP32), with automatic mixed precision and TensorFloat-32 disabled for the projection.

Columns follow ascending token ID. Before extraction, the candidates attaining each maximum were checked against the archived full-vocabulary winner set for both heads on **every** row. All winners were included. For new data, a candidate-only check can miss an outside winner. Establish coverage before interpreting a change as a change in the full-vocabulary answer.

The reported winner is the first maximum. Under unconstrained row-by-row tie decisions, disjoint top sets force a change. Only a shared unique winner forces agreement. The resulting range is a sensitivity bound. A single fixed tie rule need not attain either endpoint.

`round_bfloat16` converts the input to binary32, then rounds to nearest with ties to even at bfloat16 precision. This tests one rounding operation. It preserves representable subnormals. Hardware that flushes them to zero can differ. The FP32 projection retains all upstream approximations. No correctness labels are used in this comparison.

## A four-cell intervention

The [margin file](../examples/data/margins.csv) uses a separate, controlled two-record dispatch task. One record maps requests to groups. Both records name a different contact for each group. The ordinary question requires the contact in the other record. The exception requires the contact in the routing record.

The backbone was Llama 3 8B Instruct with 4-bit weights and a rank-eight low-rank policy update on query and value projections. A tokenwise switch activates this update independently while reading the prefix (instructions and records) and suffix (status, question and answer options). Each row retains the same item, status and order across all four cells.

| Column | Definition |
|---|---|
| `history` | One of eight training histories |
| `item` | One of 48 held-out combinations of 24 worlds and two routing assignments |
| `order` | Whether the routing record appears `first` or `last` |
| `status` | `ordinary` or `exception` for the same records |
| `base`, `prefix`, `suffix`, `both` | Target contact logit minus the alternative record's contact logit under each switch setting |

The panel retains all unedited dispatch pairs for one ordinary state and one exception state. Other prompt variants and explicit retrieval questions are outside the slice. There are 8 × 48 × 2 × 2 rows. With two relevant contacts among four options, a positive margin means **a win over the paired foil**. Another answer can still win overall.

### Factorial interaction

On ordinary questions, compute `both - prefix - suffix + base` for each row. Repeat the calculation after replacing each score by `int(margin > 0)`. Ties are losses in this strict comparison. The reported tie bounds allow each exact zero to become either a win or a loss. The additive benchmark predicts the joint score as `prefix + suffix - base` before thresholding. Compare its binary prediction with the observed joint decision per item.

### Training histories

For each order, start with a balanced matrix of eight histories and 48 paired item effects. Compute the mean of each history and give histories equal weight. Report the observed history means and the smallest and largest means after dropping one history. Two percentile bootstraps each use 20,000 draws.

1. Resample the eight history means with replacement, conditional on the fixed items. Use seed 0.
2. Resample the 384 effects individually with replacement for a comparison that ignores clustering. Use seed 1.

The implementation uses Python's `Random.choices` and linearly interpolates the 2.5th and 97.5th percentiles of sorted means. These Monte Carlo intervals can move with the seed. With eight histories the tails are especially uncertain. Inference across histories assumes those histories can be treated as independent draws. Histories sharing a trained parent may instead require clustering at that parent. Neither interval addresses simultaneous generalization to new histories and new item populations.

### Matched directions

For the routing-last order, compare the prefix-only condition to the baseline in each matched pair. Maintain a single axis, ordinary contact minus exception contact. The ordinary change is `prefix - base`. The exception change is `base - prefix` because the stored target orientation switches. A pair passes when the first change is positive and the second is negative. The half-difference measures directional movement and the half-sum captures a common shift.

The measured comparison changes question status under the same intervention. For a separate experiment that adds and subtracts a task vector, supply the two score changes relative to a shared baseline on a common axis. The included identical positive changes are an explicit toy example.

## Where the labels disagree

The [exposure file](../examples/data/exposures.csv) uses a separate schedule. Eight parent states each produced two branches with complementary rule assignments. A fixed rule consults a record by its routing role. The alternative uses its title. The target rule depends on request type. If the rules disagree, exactly one predicts the branch target.

Each row identifies `history`, `arm`, and `update`. The remaining fields count presentations, including repeats.

- `total` counts the examples in the update.
- `conflicts` counts inputs where the two fixed rules predict different labels.
- `shortcut_misses` counts target disagreements with the routing-role rule.
- `exception_misses` restricts those misses to the exception state.

The replay verifies that each branch yields the same totals, then reports the totals **per branch**. With total `n`, conflicts `c` and shortcut misses `m`, the two fixed accuracies are `1 - m/n` and `1 - (c-m)/n`. The ceiling applies only to choosing one of these two rules and holding it fixed. A richer shortcut may do better. These counts describe label exposure. They do not establish which policy a model actually learned.

## A cached pass with injected faults

[The layout](../examples/data/layout.json) comes from one recorded input. Its 229 prefix tokens precede 63 suffix tokens. The patch contains 43 positions. The replay fills native positions with distinguishable sentinel bytes. It checks a valid compact-donor splice, replaces one selected value with its background value, then separately appends padding and reads it by mistake. The corruptions are constructed. No decoder ran in this replay.

`check_suffix` assumes contiguous physical cache storage, integer masks with one for live tokens, zero-based logical positions counted across live tokens, and a suffix-relative readout index. Logical IDs on padding are ignored. Sliding caches, packed examples, position offsets and other architectures require their own contracts. The helper verifies consistency with the supplied masks. Derive those masks independently from the intended unpadded inputs.

For `check_splice`, serialize both keys and values at each native position in a stable order across layers, heads and features. If using digests, include dtype and shape. Capture sources before any mutation. The comparison can detect a wrong slot or unexpected overwrite. It cannot tell whether the upstream choice of positions was scientifically appropriate.
