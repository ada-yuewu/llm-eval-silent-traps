"""How much can a choice of winner among equal logits explain?"""

import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ._checks import finite


@dataclass(frozen=True, slots=True)
class ReadoutAudit:
    """Counts in paired rows. The bounds allow independent tie decisions per row."""

    rows: int
    native_ties: int
    reference_ties: int
    winner_changes: int
    changes_on_native_ties: int
    minimum_changes: int
    maximum_changes: int


def _winners(scores: Sequence[float]) -> set[int]:
    values = tuple(map(finite, scores))
    best = max(values)
    return {i for i, value in enumerate(values) if value == best}


def compare_readouts(
    pairs: Iterable[tuple[Sequence[float], Sequence[float]]],
) -> ReadoutAudit:
    """Compare native and reference logits in matching token order.

    Choose the lowest column index on exact ties. Two disjoint winner sets force
    a change. Two identical singletons prevent a change. Other rows can go either
    way when the tie decisions on both sides are unconstrained.
    """
    n = left_ties = right_ties = changed = on_tie = forced = possible = 0
    for native, reference in pairs:
        if len(native) < 2 or len(native) != len(reference):
            raise ValueError("each pair needs the same ordered set of at least two tokens")
        left, right = _winners(native), _winners(reference)
        flip = min(left) != min(right)
        n += 1
        left_ties += len(left) > 1
        right_ties += len(right) > 1
        changed += flip
        on_tie += flip and len(left) > 1
        forced += left.isdisjoint(right)
        possible += len(left | right) > 1
    if not n:
        raise ValueError("provide at least one paired readout")
    return ReadoutAudit(n, left_ties, right_ties, changed, on_tie, forced, possible)


def round_bfloat16(score: float) -> float:
    """Round a binary32 score to bfloat16, then return the widened result.

    This isolates one rounding operation. It cannot recover a higher precision
    projection from rounded logits. Subnormal values are retained when possible.
    """
    try:
        packed = struct.pack(">f", finite(score))
    except OverflowError as exc:
        raise ValueError("score exceeds the binary32 range") from exc
    bits = int.from_bytes(packed, "big")
    # Discard the low 16 bits, rounding halfway cases to an even retained bit.
    upper, lower = divmod(bits, 1 << 16)
    if lower > 0x8000 or (lower == 0x8000 and upper & 1):
        upper += 1
    value = float(struct.unpack(">f", (upper << 16).to_bytes(4, "big"))[0])
    return finite(value)
