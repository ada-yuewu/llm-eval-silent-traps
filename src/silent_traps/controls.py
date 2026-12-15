"""Report how much information a control condition adds."""

from collections.abc import Iterable
from dataclasses import dataclass

from ._checks import finite, integer, mean


@dataclass(frozen=True, slots=True)
class RuleCase:
    """Two fixed rule predictions, one target, and an optional frequency count."""

    target: str
    shortcut: str
    alternate: str
    count: int = 1


@dataclass(frozen=True, slots=True)
class ShortcutAudit:
    """The ceiling is over precommitting to either of the two supplied rules."""

    rows: int
    disagreements: int
    shortcut_accuracy: float
    alternate_accuracy: float
    best_fixed_accuracy: float
    shortcut_on_disagreements: float | None
    neither_correct: int


def audit_shortcuts(cases: Iterable[RuleCase]) -> ShortcutAudit:
    """Count disagreement opportunities and the best single-rule accuracy.

    Repeated labels can be collapsed into integer frequencies. Both rules may
    be wrong. With no disagreements, conditional accuracy is undefined.
    """
    total = disagree = first = second = on_conflict = neither = 0
    for case in cases:
        weight = integer(case.count, "count", minimum=1)
        if any(not label.strip() for label in (case.target, case.shortcut, case.alternate)):
            raise ValueError("rule labels must be nonempty")
        hit = case.target == case.shortcut
        other = case.target == case.alternate
        total += weight
        first += weight * hit
        second += weight * other
        neither += weight * (not hit and not other)
        if case.shortcut != case.alternate:
            disagree += weight
            on_conflict += weight * hit
    if not total:
        raise ValueError("provide at least one rule comparison")
    return ShortcutAudit(
        total,
        disagree,
        first / total,
        second / total,
        max(first, second) / total,
        on_conflict / disagree if disagree else None,
        neither,
    )


@dataclass(frozen=True, slots=True)
class DirectionAudit:
    """Changes on the same score axis in two matched conditions."""

    pairs: int
    positive_mean: float
    negative_mean: float
    directional_component: float
    common_component: float
    positive_gains: int
    both_directions: int
    same_sign: int


def audit_directions(changes: Iterable[tuple[float, float]]) -> DirectionAudit:
    """Compare matched changes expected to have positive and negative signs.

    For +/- vector perturbations, subtract a shared baseline from both scores.
    For paired contexts, subtract each context's own untreated score. Keep the
    same token contrast in both contexts, even if the target switches.
    """
    positive: list[float] = []
    negative: list[float] = []
    gains = both = same = 0
    for x, y in changes:
        positive.append(finite(x))
        negative.append(finite(y))
        gains += x > 0
        both += x > 0 > y
        same += (x > 0 and y > 0) or (x < 0 and y < 0)
    a, b = mean(positive), mean(negative)
    return DirectionAudit(len(positive), a, b, a / 2 - b / 2, a / 2 + b / 2, gains, both, same)
