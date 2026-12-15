"""Check a decoder's append-only cache layout without importing a model runtime."""

from collections.abc import Sequence
from dataclasses import dataclass

from ._checks import integer


def _mask(bits: Sequence[int]) -> tuple[int, ...]:
    if any(integer(bit, "mask bit") > 1 for bit in bits):
        raise ValueError("mask bits must be zero or one")
    return tuple(bits)


def check_suffix(
    *,
    prefix_mask: Sequence[int],
    suffix_mask: Sequence[int],
    attention_mask: Sequence[int],
    position_ids: Sequence[int],
    cache_positions: Sequence[int],
    readout_index: int,
) -> int:
    """Check one batch row using physical cache slots and logical token positions.

    Masks use integer 0/1. The full mask must equal the declared prefix followed
    by the suffix. The zero-based readout index is relative to the suffix. Padding
    occupies physical slots but contributes no logical tokens. Returns the final
    live token's logical position. Assumes an uncompressed append-only cache.
    """
    prefix, suffix = _mask(prefix_mask), _mask(suffix_mask)
    if _mask(attention_mask) != prefix + suffix:
        raise ValueError("attention mask must cover the declared prefix and suffix exactly")
    if not any(suffix):
        raise ValueError("suffix needs a live token")
    if len(position_ids) != len(suffix) or len(cache_positions) != len(suffix):
        raise ValueError("both position arrays must cover every suffix slot")
    logical = sum(prefix)
    last = -1
    for i, bit in enumerate(suffix):
        if integer(cache_positions[i], "cache position") != len(prefix) + i:
            raise ValueError(f"wrong physical cache position at suffix index {i}")
        if bit:
            if integer(position_ids[i], "position ID") != logical:
                raise ValueError(f"wrong logical position at suffix index {i}")
            logical += 1
            last = i
    if integer(readout_index, "readout index") != last:
        raise ValueError(f"readout must use the last live suffix index {last}")
    return logical - 1


@dataclass(frozen=True, slots=True)
class KVSlot:
    """Key and value bytes (or their digests) at one native prefix position."""

    position: int
    key: bytes
    value: bytes

    def __post_init__(self) -> None:
        integer(self.position, "position")
        if any(not isinstance(x, bytes) or not x for x in (self.key, self.value)):
            raise ValueError("key and value must be nonempty bytes")


def check_splice(
    *,
    background: Sequence[KVSlot],
    donor: Sequence[KVSlot],
    selected: Sequence[int],
    assembled: Sequence[KVSlot],
) -> None:
    """Check selected and untouched positions against independent source bytes.

    A compact donor contains exactly the selected native slots, in the declared
    order. A dense donor contains the entire prefix in native order. Never infer
    positions by comparing token contents. Provide both K and V from each slot.
    """
    n = len(background)
    if not n or len(assembled) != n:
        raise ValueError("background and assembly need matching nonempty prefixes")
    positions = tuple(integer(i, "selected position") for i in selected)
    if not positions or positions != tuple(sorted(set(positions))) or positions[-1] >= n:
        raise ValueError("selected positions must be nonempty, increasing and in bounds")
    native = tuple(range(n))
    if tuple(slot.position for slot in background) != native:
        raise ValueError("background must be in native order")
    source = {slot.position: slot for slot in donor}
    if tuple(slot.position for slot in donor) not in (native, positions):
        raise ValueError("donor and selected positions do not align")
    chosen = set(positions)
    for i, actual in enumerate(assembled):
        expected = source[i] if i in chosen else background[i]
        if actual != expected:
            zone = "selected" if i in chosen else "untouched"
            raise ValueError(f"incorrect key, value or position at {zone} slot {i}")
