"""A fixed item panel scored under multiple training histories."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum
from random import Random

from ._checks import finite, integer, mean


@dataclass(frozen=True, slots=True)
class Observation:
    """A paired effect for a unique history and item combination."""

    history: str
    item: str
    effect: float


@dataclass(frozen=True, slots=True)
class HistoryAudit:
    """Equal-history mean and two 95% percentile bootstrap intervals."""

    histories: int
    items_per_history: int
    estimate: float
    row_interval: tuple[float, float]
    history_interval: tuple[float, float]
    history_means: tuple[tuple[str, float], ...]
    leave_one_out: tuple[float, float]
    draws: int
    seed: int


def _interval(values: list[float], draws: int, rng: Random) -> tuple[float, float]:
    n = len(values)
    samples = sorted(fsum(rng.choices(values, k=n)) / n for _ in range(draws))

    def percentile(p: float) -> float:
        index = p * (draws - 1)
        lo = int(index)
        part = index - lo
        return finite(samples[lo] * (1 - part) + samples[lo + 1] * part)

    return percentile(0.025), percentile(0.975)


def audit_histories(
    observations: Iterable[Observation], *, draws: int = 5000, seed: int = 0
) -> HistoryAudit:
    """Compare row and history resampling with a fixed, complete item panel.

    Each history must be an independent unit for the intended claim. Use the
    same item IDs for every history. Missing or duplicate cells raise an error.
    This one-way bootstrap conditions on the items and can be unstable with
    few histories. Report all history means alongside the intervals.
    """
    integer(draws, "draws", minimum=100)
    integer(seed, "seed")
    panel: dict[str, dict[str, float]] = {}
    for obs in observations:
        if not obs.history.strip() or not obs.item.strip():
            raise ValueError("history and item IDs must be nonempty")
        block = panel.setdefault(obs.history, {})
        if obs.item in block:
            raise ValueError("duplicate history and item pair")
        block[obs.item] = finite(obs.effect)
    if len(panel) < 2:
        raise ValueError("at least two independent histories are required")
    items = sorted(next(iter(panel.values())))
    if any(sorted(block) != items for block in panel.values()):
        raise ValueError("each history must contain the same items")
    names = sorted(panel)
    rows = [panel[name][item] for name in names for item in items]
    effects = [mean(panel[name].values()) for name in names]
    omitted = [mean(effects[:i] + effects[i + 1 :]) for i in range(len(names))]
    # Separate streams keep the history distribution invariant to item duplication.
    return HistoryAudit(
        len(names),
        len(items),
        mean(effects),
        _interval(rows, draws, Random(seed + 1)),
        _interval(effects, draws, Random(seed)),
        tuple(zip(names, effects, strict=True)),
        (min(omitted), max(omitted)),
        draws,
        seed,
    )
