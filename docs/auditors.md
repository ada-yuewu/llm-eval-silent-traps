# Auditing paired outcomes

`python -m silent_traps demo` prints three constructed reports. The other commands read one UTF-8 file with a `.json` or `.csv` extension and print JSON. Use a JSON array of objects or a CSV header and one row per observation. Use strings for identifiers, finite scores, and true or false for pass outcomes. Invalid input exits with status 2. The examples below run from the source checkout after installation.

## Calibration and decision sensitivity

```sh
python -m silent_traps calibration-audit examples/data/calibration.json
```

Use one object per paired prompt. The columns are `label,candidates,reference,native`. The label is the correct zero-based token ID. Candidates are two or more distinct IDs including that label. The last two fields hold unmasked finite logits for the same vocabulary in token-ID order. In CSV, encode arrays as JSON in quoted cells. All rows must share a vocabulary width. The candidate set can vary. Use these inputs only for tasks where a single next-token target is meaningful.

```python
from silent_traps import CalibrationPair, audit_calibration

row = CalibrationPair(
    label=1,
    candidates=[1, 2],
    reference=[0, 0, 0, 0],
    native=[-2, 3, 0, -1],
)
audit = audit_calibration([row])
assert audit.reference.offlist_mass == 0.5
assert audit.overall.full_flips == 1
assert audit.overall.choice_flips == 0
```

The reference has a four-way tie. Token 0 wins over the vocabulary, token 1 among the candidates. In both cases the lowest token ID wins an exact tie, independent of candidate order. The new path favors token 1 outright.

* `full` uses every logit. `choice` recomputes softmax over candidates. Their accuracies count exact target matches. `offlist_rate` counts unrestricted winners outside the candidates as a fraction of all rows. `offlist_mass` averages the sum of omitted probabilities before renormalization.
* `brier` is the mean sum of squared differences from the one-hot label over that support. Its range is 0 to 2. `nll` is mean negative log-likelihood in nats, computed using a shifted log sum of exponentials. Per item, full loss equals choice loss minus the natural logarithm of the mass retained.
* `ece` is top-label expected calibration error. Group rows by winning probability into ten equal-width bins from 0 to 1. Include the lower edge and put 1 in the last bin. Average the absolute gap between bin accuracy and mean confidence, weighting by bin frequency. Each path and support uses its own bins. ECE can change when a single item crosses a boundary.
* `delta` subtracts reference metrics from native metrics. Accuracy and mass use fractions. `overall` and `by_margin` count changes of winning token after tie-breaking, with rates on the indicated denominator. The full reference top-two logit gap defines `<0.5`, `[0.5,1)` and `>=1`. Empty groups return zero counts and null rates. The [stress benchmark](live-model-audit.md) splits the first group at 0.25 for extra detail.

The small CLI fixture is constructed. The compact stress CSV contains reduced statistics, so it has a separate [replay test](../tests/test_stress_results.py). Raw vocabulary vectors are needed to repeat the original unmasked scoring.

## Did the intervention actually fix the error?

```sh
python -m silent_traps phantom-fix examples/data/transitions.csv --target-error swapped
```

The columns are `item_id,pre_state,post_state`. Assign a single joint state per item and time point. The matrix has pre-intervention rows, post-intervention columns, and explicit zero cells. With `B` original target errors in a panel of size `N`, count the following.

| Field | Numerator | Denominator |
|---|---|---|
| `residual` | Original target errors still in that state | B |
| `induced` | New target errors among all other items | N − B |
| `panel_post` | Residual plus induced | N |
| `genuine_recovery` | Target errors that became `both_right` | B |
| `silent_collapse` | Target errors that changed to a different `degenerate_*` state | B |

Six persistent errors among 75 originally broken items and one new error give a residual rate of 6/75 and **seven errors across the panel**. Keep the newly affected items in the calculation. The net relative reduction is `(B − residual − induced) / B`. The flag requires at least 50% reduction and at most 10% genuine recovery, including both boundaries. A zero denominator produces `null` for that rate and its intervals. A panel with no initial target error cannot trigger the flag.

The example has ten swapped items. One recovers, eight collapse and one stays swapped. A new swap elsewhere brings the total back to two. The flag is true.

Each rate includes a two-sided 95% Clopper–Pearson interval from exact binomial tail inversion and a percentile bootstrap. Binomial coverage assumes independent trials with a common probability. The bootstrap resamples whole paired items within the two original strata, fixing both stratum sizes. The initial prevalence alone uses unrestricted panel resampling. Net reduction gets a paired bootstrap interval because it combines two counts. These intervals cannot account for unrecorded dependence among items.

## Does the joint patch equal the sum of its parts?

```sh
python -m silent_traps gqa-audit examples/data/interventions.csv --welch --seed 7
```

Use one row per unique `(cluster_id, item_id)`. For both `inject` and `restore` provide `target_`, `complement_` and `joint_` deltas against the same baseline, in the same orientation. `target_pass` and `joint_pass` refer to paired restoration outcomes. The sample file shows the complete column names. Use a cluster for the independent sampling unit, such as a separately trained model.

For each item and direction, the interaction is `joint − target − complement`. The marginal contribution of the target on top of the complement is `joint − complement`. The bidirectional value averages the two within-item contrasts. The report first averages items within each cluster, then gives every cluster equal weight. `negative`, `positive` and `zero` count signs of the cluster interactions. The discordance table counts individual pairs, so large clusters contribute more rows to that table.

A sign change in the complement between directions can be hidden by averaging. Inspect `directional_asymmetry` for the overall contrast, `asymmetric_clusters` for cluster means and `asymmetric_items` for the item count. A sign of zero is distinct from either nonzero sign. An interval containing zero cannot establish equivalence. Inspect the discordant pairs, specify a scientifically meaningful tolerance and use an equivalence procedure for that separate claim.

### What varies across samples?

| Output | Sampling interpretation |
|---|---|
| `t_interval` | Student interval on K independent cluster means, K − 1 degrees of freedom. At least two clusters are required. |
| `cluster_bootstrap` | Sample K whole clusters with replacement. Each cluster contributes its paired mean. |
| `stratified_bootstrap` | Hold clusters fixed and resample matched items inside each cluster at its original size. |
| `welch_interval` | Optional Welch–Satterthwaite interval for fixed, independent strata with independent items and at least two rows in each. |

For Welch inference let `vᵢ = sᵢ² / nᵢ` use the within-cluster sample variance of the **paired interaction**. The standard error is `sqrt(sum vᵢ) / K`, with `df = (sum vᵢ)² / sum[vᵢ² / (nᵢ − 1)]`. A zero estimated standard error gives a point interval and zero total variance leaves Welch degrees of freedom undefined. With few units or common items across strata, check the independence assumptions before using the intervals.

All intervals are two-sided at 95%. Both new audits default to 5,000 bootstrap draws, seed 0, with linear percentile interpolation. Use `--draws` (at least 100) and `--seed` (nonnegative) to reproduce other draws. The implementation inverts the regularized incomplete beta function using the standard library.

Each direction exposes three ratios. The interaction can be scaled by the additive prediction or the joint effect. The marginal target contribution can be scaled by the target alone. `mean_of_cluster_ratios` averages K ratios. `ratio_of_overall_means` divides two equal-cluster means. A zero denominator makes the affected convention undefined and returns `null`. No clusters are discarded. Near-zero or sign-changing denominators can still make either ratio unstable.

For grouped-query attention and other mediator sets, see Vaidyanathan et al., *The Curse of Multiple Mediators*, NeurIPS 2026, [arXiv 2606.27510](https://arxiv.org/abs/2606.27510). The diagnostics here describe the supplied interventions and their measurement scale.

## Did the output projection change the winner?

```sh
python -m silent_traps readout-audit examples/data/paired_scores.json
```

Each object has `native` and `reference` vectors in identical token order. For CSV, quote each vector as a JSON array. The first maximum wins. Minimum and maximum changes allow independent decisions among tied winners in each row. A restricted list cannot detect omitted winners. The [live audit](live-model-audit.md) checks the whole vocabulary before restricting to four candidates.
