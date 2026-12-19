"""Paired greedy trajectories. Token positions are zero based, including the stop token."""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from itertools import combinations
from pathlib import Path
from typing import Any

PATHS = ("ref_b1_fp32head", "native_b1", "native_b8_orderA", "native_b8_orderB")
STOPS = {"L": (128001, 128009), "Q": (151645, 151643)}
VOCAB = {"L": 128256, "Q": 152064}
Row = dict[str, Any]


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("invalid or inconsistent cascade trace")


def unique(pairs: list[tuple[str, Any]]) -> Row:
    require(len(dict(pairs)) == len(pairs))
    return dict(pairs)


@dataclass(frozen=True, slots=True)
class Trace:
    """An unpadded, generated token stream with the model's own logit gaps."""

    schema: int
    model: str
    id: str
    path: str
    gold: int
    prompt_sha256: str
    input_ids_sha256: str
    batch: int
    group: int
    slot: int
    mates: list[str]
    prompt_len: int
    pad_left: int
    ids: list[int]
    margins: list[float]
    stop: str
    text: str

    def __post_init__(self) -> None:
        require(
            all(
                type(x) is int
                for x in (
                    self.schema,
                    self.gold,
                    self.batch,
                    self.group,
                    self.slot,
                    self.prompt_len,
                    self.pad_left,
                )
            )
        )
        require(
            all(
                isinstance(x, str)
                for x in (self.id, self.model, self.path, self.text, self.stop)
            )
        )
        require(self.schema == 1 and self.model in STOPS and self.path in PATHS)
        require(
            all(
                isinstance(x, str) and bool(re.fullmatch("[a-f0-9]{64}", x))
                for x in (self.prompt_sha256, self.input_ids_sha256)
            )
        )
        require(
            self.batch == (1 if self.path in PATHS[:2] else 8)
            and 0 <= self.slot < self.batch
            and self.group >= 0
        )
        require(0 < self.prompt_len <= 320 and 0 <= self.pad_left <= 320 - self.prompt_len)
        require(isinstance(self.mates, list) and all(isinstance(x, str) for x in self.mates))
        require(
            len(self.mates) == len(set(self.mates)) == self.batch - 1
            and self.id not in self.mates
        )
        require(
            isinstance(self.ids, list)
            and isinstance(self.margins, list)
            and 1 <= len(self.ids) == len(self.margins) <= 160
        )
        require(all(type(k) is int and 0 <= k < VOCAB[self.model] for k in self.ids))
        require(
            all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in self.margins)
        )
        require(not set(self.ids[:-1]).intersection(STOPS[self.model]))
        require(
            self.stop == "eos"
            if self.ids[-1] in STOPS[self.model]
            else self.stop == "limit" and len(self.ids) == 160
        )


def load_traces(path: Path) -> Iterator[Trace]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            obj = json.loads(line, object_pairs_hook=unique)
            require(isinstance(obj, dict) and set(obj) == {f.name for f in fields(Trace)})
            yield Trace(**obj)


def answer(t: str) -> int | None:
    lines = t.rstrip().splitlines()
    if sum(s.count("Final Answer:") for s in lines) != 1:
        return None
    hit = re.fullmatch(r"Final Answer: ([+-]?[0-9]+)", lines[-1])
    return int(hit[1]) if hit else None


def band(x: float | None) -> str:
    if x is None:
        return "absent"
    return ("<0.25", "[0.25,0.5)", "[0.5,1)", ">=1")[sum(x >= k for k in (0.25, 0.5, 1))]


def pair(a: Trace, b: Trace) -> Row:
    require(
        (a.model, a.id, a.gold, a.prompt_len, a.prompt_sha256, a.input_ids_sha256)
        == (b.model, b.id, b.gold, b.prompt_len, b.prompt_sha256, b.input_ids_sha256)
    )
    idx = next(
        (i for i in range(min(len(a.ids), len(b.ids))) if a.ids[i] != b.ids[i]),
        min(len(a.ids), len(b.ids)),
    )
    exact = a.ids == b.ids
    require(not exact or a.text == b.text)
    g, h = [z.margins[idx] if idx < len(z.ids) else None for z in (a, b)]
    x, y = answer(a.text), answer(b.text)
    return dict(
        model=a.model,
        id=a.id,
        left=a.path,
        right=b.path,
        exact=exact,
        t_star=None if exact else idx,
        gap_left=g,
        gap_right=h,
        bin_left=band(g),
        bin_right=band(h),
        parse_left=x is not None,
        parse_right=y is not None,
        ans_left=x,
        ans_right=y,
        answer_flip=None if x is None or y is None else x != y,
        correct_left=x == a.gold,
        correct_right=y == a.gold,
        transition=("r" if x == a.gold else "w") + ("r" if y == a.gold else "w"),
        pad_changed=a.pad_left != b.pad_left,
        mates_changed=set(a.mates) != set(b.mates),
    )


def ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def compare(items: list[tuple[Trace, Trace]]) -> tuple[Row, list[Row]]:
    rows = [pair(a, b) for a, b in items]
    div = [r for r in rows if not r["exact"]]
    n = len(rows)
    counts = Counter(r["transition"] for r in rows)
    k = sum(r["answer_flip"] is not None for r in div)
    f = sum(r["answer_flip"] is True for r in div)

    def by_gap(side: str) -> Row:
        at_risk: Counter[str] = Counter()
        for (a, b), r in zip(items, rows, strict=True):
            t = r["t_star"]
            lim = min(len(a.ids), len(b.ids)) if t is None else t + 1
            at_risk.update(band(x) for x in (a if side == "left" else b).margins[:lim])
        return dict(
            divergent=dict(Counter(r["bin_" + side] for r in div)),
            risk=dict(at_risk),
            ties=sum(r["gap_" + side] == 0 for r in div),
        )

    sub = {}
    for flag in [False, True]:
        block = [r for r in rows if r["pad_changed"] == flag]
        sub[str(flag)] = dict(
            n=len(block),
            div=sum(not r["exact"] for r in block),
            flip=sum(r["answer_flip"] is True for r in block),
        )
    report = dict(
        model=rows[0]["model"],
        left=rows[0]["left"],
        right=rows[0]["right"],
        n=n,
        exact_n=n - len(div),
        exact_rate=1 - len(div) / n,
        div_n=len(div),
        t_hist=dict(Counter(str(r["t_star"]) for r in div)),
        both_valid_n=sum(r["answer_flip"] is not None for r in rows),
        div_both_valid_n=k,
        same_final_n=k - f,
        flip_n=f,
        flip_per_div_valid=ratio(f, k),
        flip_per_div=ratio(f, len(div)),
        flip_rate=f / n,
        parse_matrix=dict(
            Counter(str(int(r["parse_left"])) + str(int(r["parse_right"])) for r in rows)
        ),
        rw=counts["rw"],
        wr=counts["wr"],
        rr=counts["rr"],
        ww=counts["ww"],
        delta_acc=(counts["wr"] - counts["rw"]) / n,
        gross_churn=(counts["wr"] + counts["rw"]) / n,
        margin_bins={s: by_gap(s) for s in ["left", "right"]},
        stop_matrix=dict(Counter(a.stop + "/" + b.stop for a, b in items)),
        pad_strata=sub,
    )
    return report, rows


def reduce_traces(traces: Iterable[Trace]) -> tuple[Row, list[Row]]:
    table: dict[tuple[str, str, str], Trace] = {}
    groups: dict[tuple[str, str, int], list[Trace]] = {}
    for t in traces:
        k = (t.model, t.path, t.id)
        require(k not in table)
        table[k] = t
        groups.setdefault((t.model, t.path, t.group), []).append(t)
    require(bool(table))
    for group in groups.values():
        n = group[0].batch
        require(len(group) == n and {r.slot for r in group} == set(range(n)))
        for r in group:
            require(set(r.mates) == {z.id for z in group} - {r.id})
            require(r.prompt_len + r.pad_left == max(z.prompt_len for z in group))
    stats = []
    pairs = []
    for m in sorted({k[0] for k in table}):
        ids = sorted({k[2] for k in table if k[0] == m})
        require(ids == [f"{i:03}" for i in range(256)])
        require(all((m, p, i) in table for i in ids for p in PATHS))
        for i in ids:
            a, b = (table[m, x, i] for x in PATHS[2:])
            require(a.slot == b.slot and not set(a.mates).intersection(b.mates))
        for p, q in combinations(PATHS, 2):
            report, rows = compare([(table[m, p, i], table[m, q, i]) for i in ids])
            stats.append(report)
            pairs.extend(rows)
    return dict(schema=1, comparisons=stats), pairs


def audit_cascade(traces: Iterable[Trace]) -> Row:
    """Summarize all six directed comparisons per panel in canonical path order."""
    return reduce_traces(traces)[0]
