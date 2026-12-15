"""Small validation helpers shared by the numeric diagnostics."""

import math
from collections.abc import Iterable


def finite(x: float) -> float:
    if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
        raise ValueError("scores must be finite real numbers")
    return float(x)


def mean(values: Iterable[float]) -> float:
    data = tuple(values)
    if not data:
        raise ValueError("provide at least one observation")
    return finite(math.fsum(data) / len(data))


def integer(x: int, label: str, minimum: int = 0) -> int:
    if isinstance(x, bool) or not isinstance(x, int) or x < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return x
