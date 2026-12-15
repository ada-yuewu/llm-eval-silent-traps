"""Compute the same diagnostics on archived measurements and explicit toy cases."""

import csv
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from silent_traps import (
    DirectionAudit,
    HistoryAudit,
    InteractionAudit,
    KVSlot,
    Margins,
    Observation,
    ReadoutAudit,
    RuleCase,
    ShortcutAudit,
    audit_directions,
    audit_histories,
    audit_interaction,
    audit_shortcuts,
    check_splice,
    check_suffix,
    compare_readouts,
    round_bfloat16,
)

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Schedule:
    per_arm: ShortcutAudit
    arms: int
    updates_per_arm: int
    updates_without_conflicts: int
    updates_without_shortcut_misses: int
    exception_misses: int


@dataclass(frozen=True)
class Measurements:
    readouts: ReadoutAudit
    projected_scores: int
    reproduced_by_rounding: int
    ordinary_first: InteractionAudit
    ordinary_last: InteractionAudit
    history_first: HistoryAudit
    history_last: HistoryAudit
    prefix_effect_last: DirectionAudit
    schedule: Schedule


@dataclass(frozen=True)
class Construction:
    additive: InteractionAudit
    common_shift: DirectionAudit
    native_prefix_slots: int
    native_suffix_slots: int
    selected_positions: int
    clean_readout_position: int
    detected_corrupt_value: bool
    detected_padded_readout: bool


def _readouts() -> Iterator[tuple[list[float], list[float]]]:
    with (DATA / "readouts.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            yield (
                [float(row[f"native_{i}"]) for i in range(4)],
                [float(row[f"reference_{i}"]) for i in range(4)],
            )


def _schedule() -> Schedule:
    # These labels stand for equivalence classes. Only matching matters.
    groups: dict[tuple[str, str], list[tuple[int, ...]]] = defaultdict(list)
    keys = ("update", "total", "conflicts", "shortcut_misses", "exception_misses")
    with (DATA / "exposures.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["history"], row["arm"]].append(tuple(int(row[k]) for k in keys))
    summaries = set()
    for rows in groups.values():
        if sorted(r[0] for r in rows) != list(range(1, len(rows) + 1)):
            raise ValueError("incomplete update sequence")
        if any(not 0 <= e <= m <= c <= n for _, n, c, m, e in rows):
            raise ValueError("inconsistent exposure counts")
        _, n, c, m, e = (sum(xs) for xs in zip(*rows, strict=True))
        scores = audit_shortcuts(
            [
                RuleCase("same", "same", "same", n - c),
                RuleCase("old", "old", "new", c - m),
                RuleCase("new", "old", "new", m),
            ]
        )
        summaries.add(
            (
                scores,
                len(rows),
                sum(r[2] == 0 for r in rows),
                sum(r[3] == 0 for r in rows),
                e,
            )
        )
    if len(summaries) != 1:
        raise ValueError("the reported schedule must hold for every arm")
    scores, steps, empty, easy, rare = summaries.pop()
    return Schedule(scores, len(groups), steps, empty, easy, rare)


def measure() -> Measurements:
    panel: dict[tuple[str, str], dict[tuple[str, str], Margins]] = defaultdict(dict)
    with (DATA / "margins.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            group = panel[row["order"], row["status"]]
            key = row["history"], row["item"]
            if key in group:
                raise ValueError("duplicate item in margin panel")
            group[key] = Margins(*(float(row[k]) for k in ("base", "prefix", "suffix", "both")))
    first, last = panel["first", "ordinary"], panel["last", "ordinary"]
    if any(group.keys() != first.keys() for group in panel.values()) or len(panel) != 4:
        raise ValueError("incomplete factorial design")

    def intervals(group: dict[tuple[str, str], Margins]) -> HistoryAudit:
        return audit_histories(
            (Observation(h, i, cells.interaction) for (h, i), cells in group.items()),
            draws=20_000,
            seed=0,
        )

    # The exception target is reversed. Negate its margins to stay on the same
    # answer axis as the ordinary question before subtracting the baseline.
    matched = []
    for key, ordinary in last.items():
        exception = panel["last", "exception"][key]
        matched.append((ordinary.first - ordinary.base, exception.base - exception.first))
    readouts = list(_readouts())
    compared = [a == round_bfloat16(b) for x, y in readouts for a, b in zip(x, y, strict=True)]
    return Measurements(
        compare_readouts(readouts),
        len(compared),
        sum(compared),
        audit_interaction(first.values()),
        audit_interaction(last.values()),
        intervals(first),
        intervals(last),
        audit_directions(matched),
        _schedule(),
    )


def construct() -> Construction:
    """Only the slot geometry is archival. The cache bytes and faults are synthetic."""
    layout = json.loads((DATA / "layout.json").read_text(encoding="utf-8"))
    prefix = int(layout["prefix_width"])
    suffix = int(layout["suffix_width"])
    positions = tuple(int(x) for x in layout["positions"])

    def slot(i: int, label: str) -> KVSlot:
        return KVSlot(i, f"key/{label}/{i}".encode(), f"value/{label}/{i}".encode())

    base = [slot(i, "old") for i in range(prefix)]
    donor = [slot(i, "new") for i in positions]
    output = base.copy()
    for i, source in zip(positions, donor, strict=True):
        output[i] = source
    check_splice(background=base, donor=donor, selected=positions, assembled=output)
    first = positions[0]
    output[first] = KVSlot(first, donor[0].key, base[first].value)
    try:
        check_splice(background=base, donor=donor, selected=positions, assembled=output)
    except ValueError as exc:
        caught_value = "selected slot" in str(exc)
    else:
        caught_value = False

    def readout(pads: int) -> int:
        return check_suffix(
            prefix_mask=[1] * prefix,
            suffix_mask=[1] * suffix + [0] * pads,
            attention_mask=[1] * (prefix + suffix) + [0] * pads,
            position_ids=list(range(prefix, prefix + suffix)) + [0] * pads,
            cache_positions=range(prefix, prefix + suffix + pads),
            readout_index=suffix - 1 + pads,
        )

    correct = readout(0)
    try:
        readout(1)
    except ValueError as exc:
        caught_pad = "last live" in str(exc)
    else:
        caught_pad = False
    return Construction(
        audit_interaction([Margins(-3, -1, -1, 1)]),
        audit_directions([(1.0, 1.0)]),
        prefix,
        suffix,
        len(positions),
        correct,
        caught_value,
        caught_pad,
    )
