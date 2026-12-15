"""Track failure-mode substitution in a paired panel of joint task outcomes."""

from collections.abc import Iterable
from dataclasses import dataclass
from random import Random

from ._checks import integer
from ._intervals import Interval, clopper_pearson, percentile_interval


@dataclass(frozen=True, slots=True)
class Transition:
    """One joint outcome before and after an intervention on the same item."""

    item_id: str
    pre_state: str
    post_state: str


@dataclass(frozen=True, slots=True)
class Rate:
    """Counts stay visible even if the denominator is zero."""

    count: int
    denominator: int
    rate: float | None
    clopper_pearson: Interval | None
    bootstrap: Interval | None


@dataclass(frozen=True, slots=True)
class PhantomFixAudit:
    """The transition matrix includes zero cells. Rows are pre-intervention states."""

    rows: int
    target_error: str
    transitions: dict[str, dict[str, int]]
    original: Rate
    residual: Rate
    induced: Rate
    panel_post: Rate
    genuine_recovery: Rate
    silent_collapse: Rate
    other_substitutions: int
    target_error_reduction: float | None
    reduction_bootstrap: Interval | None
    phantom_fix_flag: bool
    draws: int
    seed: int


def _label(value: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("provide nonempty IDs and states without surrounding whitespace")
    return value


def _rate(count: int, n: int, samples: list[int]) -> Rate:
    if not n:
        return Rate(count, n, None, None, None)
    boot = percentile_interval([k / n for k in samples])
    return Rate(count, n, count / n, clopper_pearson(count, n), boot)


def audit_phantom_fix(
    rows: Iterable[Transition],
    *,
    target_error: str = "swapped",
    draws: int = 5000,
    seed: int = 0,
) -> PhantomFixAudit:
    """Separate residual, induced and panel-wide errors.

    Recovery means both_right. Collapse means a *different* degenerate_* state.
    Flag a net reduction of at least half with at most one in ten recovered.
    Bootstrap paired items within the original target and non-target strata,
    conditioning on their sizes. The original prevalence uses a panel bootstrap.
    Exact binomial intervals assume independent trials with a common probability.
    """
    integer(draws, "draws", 100)
    integer(seed, "seed")
    if _label(target_error) == "both_right":
        raise ValueError("the target error cannot be both_right")
    pairs: dict[str, tuple[str, str]] = {}
    states = {target_error, "both_right"}
    for row in rows:
        if _label(row.item_id) in pairs:
            raise ValueError("duplicate item ID")
        pairs[row.item_id] = (_label(row.pre_state), _label(row.post_state))
        states.update(pairs[row.item_id])
    if not pairs:
        raise ValueError("provide at least one transition")
    labels = sorted(states)
    matrix = {a: dict.fromkeys(labels, 0) for a in labels}
    inside: list[str] = []
    outside: list[str] = []
    for item in sorted(pairs):
        pre, post = pairs[item]
        matrix[pre][post] += 1
        (inside if pre == target_error else outside).append(post)
    n, broken = len(pairs), len(inside)
    residual = inside.count(target_error)
    induced = outside.count(target_error)
    post_total = residual + induced
    recovered = inside.count("both_right")
    collapse_states = {s for s in states if s != target_error and s.startswith("degenerate_")}
    collapsed = sum(s in collapse_states for s in inside)

    rng = Random(seed)
    residuals, inductions, recoveries, collapses = [], [], [], []
    for _ in range(draws):
        sample = rng.choices(inside, k=broken)
        residuals.append(sample.count(target_error))
        recoveries.append(sample.count("both_right"))
        collapses.append(sum(s in collapse_states for s in sample))
        inductions.append(rng.choices(outside, k=n - broken).count(target_error))
    totals = [r + i for r, i in zip(residuals, inductions, strict=True)]
    original = [pre for pre, _ in sorted(pairs.values())]
    counts = [rng.choices(original, k=n).count(target_error) for _ in range(draws)]
    return PhantomFixAudit(
        n,
        target_error,
        matrix,
        _rate(broken, n, counts),
        _rate(residual, broken, residuals),
        _rate(induced, n - broken, inductions),
        _rate(post_total, n, totals),
        _rate(recovered, broken, recoveries),
        _rate(collapsed, broken, collapses),
        broken - residual - recovered - collapsed,
        (broken - post_total) / broken if broken else None,
        percentile_interval([(broken - k) / broken for k in totals]) if broken else None,
        broken > 0 and 2 * post_total <= broken and 10 * recovered <= broken,
        draws,
        seed,
    )
