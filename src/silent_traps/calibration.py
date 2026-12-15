"""Paired first-token calibration for a full vocabulary and a candidate subset."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import exp, fsum, log

from ._checks import finite, integer, mean


@dataclass(frozen=True, slots=True)
class CalibrationPair:
    """Two vectors in common token-ID order and a correct candidate token ID."""

    label: int
    candidates: Sequence[int]
    reference: Sequence[float]
    native: Sequence[float]


@dataclass(frozen=True, slots=True)
class Scores:
    """Top accuracy, multiclass Brier sum, ten-bin top-label ECE and NLL in nats."""

    accuracy: float
    brier: float
    ece: float
    nll: float


@dataclass(frozen=True, slots=True)
class CalibrationMetrics:
    """Full and conditional scores, mean omitted probability and off-list frequency."""

    full: Scores
    choice: Scores
    offlist_mass: float
    offlist_rate: float


@dataclass(frozen=True, slots=True)
class FlipRates:
    """Rates are undefined for empty strata. Counts always include ties."""

    n: int
    full_flips: int
    choice_flips: int
    full_rate: float | None
    choice_rate: float | None


@dataclass(frozen=True, slots=True)
class CalibrationAudit:
    """Deltas are native minus reference. Margins use the full reference vocabulary."""

    reference: CalibrationMetrics
    native: CalibrationMetrics
    delta: CalibrationMetrics
    overall: FlipRates
    by_margin: dict[str, FlipRates]


@dataclass(frozen=True, slots=True)
class _Decision:
    winner: int
    margin: float
    confidence: float
    correct: bool
    brier: float
    nll: float


@dataclass(frozen=True, slots=True)
class _Reading:
    full: _Decision
    choice: _Decision
    offlist_mass: float


def _decision(
    logits: tuple[float, ...], tokens: Sequence[int], label: int
) -> tuple[_Decision, list[float]]:
    # Both supports are sorted by token ID. max returns the first equal maximum.
    best = max(tokens, key=logits.__getitem__)
    peak = logits[best]
    gap = finite(peak - max(logits[i] for i in tokens if i != best))
    weights = [exp(logits[i] - peak) for i in tokens]
    z = fsum(weights)
    prob = [w / z for w in weights]
    brier = fsum((p - (i == label)) ** 2 for i, p in zip(tokens, prob, strict=True))
    # Do not log a rounded probability or add log(z) to a huge common offset.
    loss = finite((peak - logits[label]) + log(z))
    return _Decision(best, gap, 1.0 / z, best == label, brier, loss), prob


def _read(values: Sequence[float], candidates: list[int], label: int) -> _Reading:
    logits = tuple(map(finite, values))
    full, prob = _decision(logits, range(len(logits)), label)
    choice, _ = _decision(logits, candidates, label)
    allowed = set(candidates)
    mass = fsum(p for i, p in enumerate(prob) if i not in allowed)
    return _Reading(full, choice, mass)


def _scores(rows: Sequence[_Decision]) -> Scores:
    # Each bin contributes |sum(confidence - correctness)| / N, including empty bins.
    bins: list[list[float]] = [[] for _ in range(10)]
    for row in rows:
        bins[min(9, int(10 * row.confidence))].append(row.confidence - row.correct)
    return Scores(
        mean(float(row.correct) for row in rows),
        mean(row.brier for row in rows),
        fsum(abs(fsum(bucket)) for bucket in bins) / len(rows),
        mean(row.nll for row in rows),
    )


def _metrics(rows: Sequence[_Reading]) -> CalibrationMetrics:
    return CalibrationMetrics(
        _scores([r.full for r in rows]),
        _scores([r.choice for r in rows]),
        mean(r.offlist_mass for r in rows),
        mean(float(r.full.winner != r.choice.winner) for r in rows),
    )


def _delta(a: CalibrationMetrics, b: CalibrationMetrics) -> CalibrationMetrics:
    def subtract(x: Scores, y: Scores) -> Scores:
        return Scores(x.accuracy - y.accuracy, x.brier - y.brier, x.ece - y.ece, x.nll - y.nll)

    return CalibrationMetrics(
        subtract(a.full, b.full),
        subtract(a.choice, b.choice),
        a.offlist_mass - b.offlist_mass,
        a.offlist_rate - b.offlist_rate,
    )


def _flips(pairs: Iterable[tuple[_Reading, _Reading]]) -> FlipRates:
    n = full = choice = 0
    for base, path in pairs:
        n += 1
        full += base.full.winner != path.full.winner
        choice += base.choice.winner != path.choice.winner
    return FlipRates(n, full, choice, full / n if n else None, choice / n if n else None)


def audit_calibration(pairs: Iterable[CalibrationPair]) -> CalibrationAudit:
    """Compare paired logits without masking the reference gap or off-list mass.

    Candidates are distinct token IDs and can vary by row. The lowest token ID
    wins exact ties. Bin the full reference gap at 0.5 and 1.0 logits. A label
    outside the candidates would have undefined conditional loss and is rejected.
    """
    rows: list[tuple[_Reading, _Reading]] = []
    width = None
    for pair in pairs:
        label = integer(pair.label, "label")
        ids = sorted(integer(i, "candidate") for i in pair.candidates)
        if len(ids) < 2 or len(ids) != len(set(ids)):
            raise ValueError("provide at least two distinct candidate IDs")
        if width is None:
            width = len(pair.reference)
        if len(pair.reference) != width or len(pair.native) != width:
            raise ValueError("use a common vocabulary for every pair")
        if ids[-1] >= width or label not in ids:
            raise ValueError("candidate IDs must be in range and include the correct label")
        rows.append((_read(pair.reference, ids, label), _read(pair.native, ids, label)))
    if not rows:
        raise ValueError("provide at least one calibration pair")
    base = _metrics([r for r, _ in rows])
    path = _metrics([r for _, r in rows])
    bands = {
        "<0.5": _flips((a, b) for a, b in rows if a.full.margin < 0.5),
        "[0.5,1)": _flips((a, b) for a, b in rows if 0.5 <= a.full.margin < 1),
        ">=1": _flips((a, b) for a, b in rows if a.full.margin >= 1),
    }
    return CalibrationAudit(base, path, _delta(path, base), _flips(rows), bands)
