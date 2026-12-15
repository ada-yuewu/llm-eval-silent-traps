"""Estimate a factorial contrast before and after a decision threshold."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum

from ._checks import finite, mean


@dataclass(frozen=True, slots=True)
class Margins:
    """Four matched score differences in the same orientation, one per condition."""

    base: float
    first: float
    second: float
    both: float

    def __post_init__(self) -> None:
        for value in (self.base, self.first, self.second, self.both):
            finite(value)

    @property
    def additive_both(self) -> float:
        """Joint score predicted from the other three cells under additivity."""
        return finite(fsum([self.first, self.second, -self.base]))

    @property
    def interaction(self) -> float:
        return finite(fsum([self.base, -self.first, -self.second, self.both]))


@dataclass(frozen=True, slots=True)
class InteractionAudit:
    """Decision contrasts are in probability units. Multiply by 100 for points."""

    rows: int
    margin_interaction: float
    mean_absolute_interaction: float
    decision_interaction: float
    decision_bounds: tuple[float, float]
    additive_decision_interaction: float
    additive_mismatches: int
    rows_with_ties: int


def audit_interaction(rows: Iterable[Margins]) -> InteractionAudit:
    """Apply a strict positive-margin test *inside* each row, then average.

    Bounds let every exact zero independently win or lose. The additive replay
    replaces only the joint margin. Agreement on the decision can coexist with
    substantial errors in the predicted margins.
    """
    differences: list[float] = []
    decision = additive = lower = upper = mismatches = tied = 0
    for row in rows:
        a, b, c, d = row.base, row.first, row.second, row.both
        predicted = row.additive_both
        differences.append(row.interaction)
        shared = (a > 0) - (b > 0) - (c > 0)
        decision += shared + (d > 0)
        additive += shared + (predicted > 0)
        mismatches += (d > 0) != (predicted > 0)
        lower += (a > 0) - (b >= 0) - (c >= 0) + (d > 0)
        upper += (a >= 0) - (b > 0) - (c > 0) + (d >= 0)
        tied += 0 in (a, b, c, d)
    n = len(differences)
    return InteractionAudit(
        n,
        mean(differences),
        mean(map(abs, differences)),
        decision / n,
        (lower / n, upper / n),
        additive / n,
        mismatches,
        tied,
    )
