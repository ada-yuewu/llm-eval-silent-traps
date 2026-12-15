"""Non-additivity in grouped-query attention or other multi-component patches.

Motivation: Vaidyanathan et al., NeurIPS 2026, *The Curse of Multiple Mediators*,
arXiv:2606.27510. This diagnostic describes observed contrasts on the supplied
scale. It does not identify a causal mechanism from those contrasts alone.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, sqrt
from random import Random
from statistics import variance

from ._checks import finite, integer, mean
from ._intervals import Interval, percentile_interval, student_interval


@dataclass(frozen=True, slots=True)
class Intervention:
    """Use the same orientation and baseline for all deltas in a direction."""

    cluster_id: str
    item_id: str
    target_inject: float
    target_restore: float
    complement_inject: float
    complement_restore: float
    joint_inject: float
    joint_restore: float
    target_pass: bool
    joint_pass: bool

    def __post_init__(self) -> None:
        for key in (self.cluster_id, self.item_id):
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("provide nonempty IDs without surrounding whitespace")
        for value in (
            self.target_inject,
            self.target_restore,
            self.complement_inject,
            self.complement_restore,
            self.joint_inject,
            self.joint_restore,
        ):
            finite(value)
        if not isinstance(self.target_pass, bool) or not isinstance(self.joint_pass, bool):
            raise ValueError("restoration outcomes must be booleans")


@dataclass(frozen=True, slots=True)
class Contrast:
    """Raw deltas, joint minus additive, and joint minus complement."""

    target: float
    complement: float
    joint: float
    interaction: float
    marginal_target: float


@dataclass(frozen=True, slots=True)
class Ratio:
    """No cluster is silently dropped when its denominator is zero."""

    mean_of_cluster_ratios: float | None
    ratio_of_overall_means: float | None


@dataclass(frozen=True, slots=True)
class Direction:
    """Equal-cluster estimates with two-sided 95% intervals for interaction."""

    estimate: Contrast
    clusters: dict[str, Contrast]
    negative: int
    positive: int
    zero: int
    t_interval: Interval
    stratified_bootstrap: Interval
    cluster_bootstrap: Interval
    welch_interval: Interval | None
    welch_df: float | None
    interaction_over_additive: Ratio
    interaction_over_joint: Ratio
    marginal_over_target: Ratio


@dataclass(frozen=True, slots=True)
class Discordance:
    """Counts for matched restoration decisions at the item level."""

    both_pass: int
    target_only_pass: int
    joint_only_pass: int
    neither_pass: int


@dataclass(frozen=True, slots=True)
class GQAAudit:
    """Directional and bidirectional estimates, with paired restoration counts."""

    rows: int
    cluster_sizes: dict[str, int]
    inject: Direction
    restore: Direction
    bidirectional: Direction
    directional_asymmetry: bool
    asymmetric_clusters: tuple[str, ...]
    asymmetric_items: int
    discordance: Discordance
    warnings: tuple[str, ...]
    draws: int
    seed: int


def _contrast(target: float, complement: float, joint: float) -> Contrast:
    return Contrast(
        target,
        complement,
        joint,
        finite(fsum([joint, -target, -complement])),
        finite(fsum([joint, -complement])),
    )


def _average(rows: list[Contrast]) -> Contrast:
    # Preserve within-row cancellation before taking group means.
    return Contrast(
        mean(r.target for r in rows),
        mean(r.complement for r in rows),
        mean(r.joint for r in rows),
        mean(r.interaction for r in rows),
        mean(r.marginal_target for r in rows),
    )


def _ratio(num: list[float], den: list[float]) -> Ratio:
    return Ratio(
        mean(a / b for a, b in zip(num, den, strict=True)) if all(den) else None,
        finite(mean(num) / mean(den)) if mean(den) else None,
    )


def _direction(
    groups: dict[str, list[Contrast]], draws: int, seed: int, welch: bool
) -> Direction:
    blocks = {key: _average(rows) for key, rows in groups.items()}
    units = list(blocks.values())
    n = len(units)
    summary = _average(units)
    center = summary.interaction
    effects = [r.interaction for r in units]
    strata = [[r.interaction for r in rows] for rows in groups.values()]
    rng, by_cluster = Random(seed), Random(seed + 1)
    # Each draw uses the same row indices for all three directions.
    fixed = [
        fsum(fsum(rng.choices(s, k=len(s))) / len(s) for s in strata) / n for _ in range(draws)
    ]
    random_clusters = [fsum(by_cluster.choices(effects, k=n)) / n for _ in range(draws)]
    df = interval = None
    if welch:
        if any(len(s) < 2 for s in strata):
            raise ValueError("Welch requires at least two items per cluster")
        # Fixed, independent strata. Estimate variance on paired contrasts.
        components = [variance(s) / len(s) for s in strata]
        total = fsum(components)
        if total:
            df = 1 / fsum(
                (v / total) ** 2 / (len(s) - 1) for v, s in zip(components, strata, strict=True)
            )
            interval = student_interval(center, sqrt(total) / n, df)
        else:
            interval = (center, center)
    return Direction(
        summary,
        blocks,
        sum(x < 0 for x in effects),
        sum(x > 0 for x in effects),
        effects.count(0),
        student_interval(center, sqrt(variance(effects) / n), n - 1),
        percentile_interval(fixed),
        percentile_interval(random_clusters),
        interval,
        df,
        _ratio(effects, [finite(r.target + r.complement) for r in units]),
        _ratio(effects, [r.joint for r in units]),
        _ratio([r.marginal_target for r in units], [r.target for r in units]),
    )


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def audit_gqa(
    rows: Iterable[Intervention], *, draws: int = 5000, seed: int = 0, welch: bool = False
) -> GQAAudit:
    """Compute paired interactions before averaging items, directions or clusters.

    The default t interval uses independent cluster means. The optional
    Welch-Satterthwaite interval conditions on fixed clusters and assumes
    independent items within each. Never treat paired directions as independent.
    Both bootstrap targets are reported. Zero variance gives a point interval.
    """
    integer(draws, "draws", 100)
    integer(seed, "seed")
    panel: dict[tuple[str, str], Intervention] = {}
    for row in rows:
        key = (row.cluster_id, row.item_id)
        if key in panel:
            raise ValueError("duplicate cluster and item pair")
        panel[key] = row
    injections: dict[str, list[Contrast]] = {}
    restorations: dict[str, list[Contrast]] = {}
    averages: dict[str, list[Contrast]] = {}
    counts = [0] * 4
    for key in sorted(panel):
        row = panel[key]
        cluster = row.cluster_id
        a = _contrast(row.target_inject, row.complement_inject, row.joint_inject)
        b = _contrast(row.target_restore, row.complement_restore, row.joint_restore)
        injections.setdefault(cluster, []).append(a)
        restorations.setdefault(cluster, []).append(b)
        averages.setdefault(cluster, []).append(_average([a, b]))
        counts[2 * int(not row.target_pass) + int(not row.joint_pass)] += 1
    if len(injections) < 2:
        raise ValueError("at least two independent clusters are required")
    inject = _direction(injections, draws, seed, welch)
    restore = _direction(restorations, draws, seed, welch)
    paired = _direction(averages, draws, seed, welch)
    asymmetric = _sign(inject.estimate.complement) != _sign(restore.estimate.complement)
    differing = tuple(
        c
        for c in injections
        if _sign(inject.clusters[c].complement) != _sign(restore.clusters[c].complement)
    )
    item_count = sum(
        _sign(r.complement_inject) != _sign(r.complement_restore) for r in panel.values()
    )
    warnings: list[str] = []
    if asymmetric or differing or item_count:
        warnings.append(
            "Complement signs differ by direction. A bidirectional average cannot "
            "establish unidirectional opposition."
        )
    if counts[1] + counts[2]:
        for label, direction in (("inject", inject), ("restore", restore), ("both", paired)):
            intervals = (
                direction.t_interval,
                direction.stratified_bootstrap,
                direction.cluster_bootstrap,
                direction.welch_interval,
            )
            if any(ci and ci[0] <= 0 <= ci[1] for ci in intervals):
                warnings.append(
                    f"{label} has an interval containing zero. This does not establish "
                    "equivalence. Paired restoration decisions disagree."
                )
    return GQAAudit(
        len(panel),
        {k: len(v) for k, v in injections.items()},
        inject,
        restore,
        paired,
        asymmetric,
        differing,
        item_count,
        Discordance(*counts),
        tuple(warnings),
        draws,
        seed,
    )
