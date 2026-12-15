"""Replay the published tables using only the compact CSV and the standard library."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import quantiles

import pytest

from silent_traps import compare_readouts

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


@pytest.mark.parametrize("model", ["L", "Q"])
def test_live_panel(model: str) -> None:
    table = DATA / "live_m0_per_prompt.csv"
    summary = DATA / "live_m0_summary.json"
    assert table.stat().st_size + summary.stat().st_size < 1_000_000
    data = json.loads(summary.read_text())["models"][model]
    meta = data["run"]
    with table.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == meta["model"]]
    assert [int(r["item"]) for r in rows] == list(range(256))
    assert Counter(r["gold_letter"] for r in rows) == dict.fromkeys("ABCD", 64)

    def vector(r: dict[str, str], path: str) -> list[float]:
        return [float(r[f"{path}_{c}"]) for c in "ABCD"]

    paired = compare_readouts((vector(r, "batch_1"), vector(r, "gold")) for r in rows)
    assert paired.native_ties == data["readouts"]["batch_1"]["option_tie"]
    assert paired.reference_ties == data["readouts"]["gold"]["option_tie"]
    assert paired.winner_changes == data["comparisons"]["native_1_vs_gold"]["choice_flip"]
    for path, counts in data["readouts"].items():
        first = [int(r[path + "_top1"]) for r in rows]
        assert counts["offlist"] == sum(t not in meta["candidates"] for t in first)
        assert counts["full_correct"] == sum(
            t == meta["candidates"]["ABCD".index(r["gold_letter"])]
            for r, t in zip(rows, first, strict=True)
        )
        for r in rows:
            assert int(r[path + "_top1"]) != int(r[path + "_top2"])
            margin = float(r[path + "_logit1"]) - float(r[path + "_logit2"])
            assert margin == float(r[path + "_margin"]) >= 0
    for label, m in data["comparisons"].items():
        path, base = m["path"], m["reference"]
        count = strong = flips = 0
        for r in rows:
            equal = r[path + "_top1"] == r[base + "_top1"]
            count += equal
            strong += float(r[base + "_margin"]) >= 1
            flips += (not equal) and float(r[base + "_margin"]) >= 1
            delta = max(
                abs(a - b) for a, b in zip(vector(r, path), vector(r, base), strict=True)
            )
            assert delta == float(r[label + "_max4"]) <= float(r[label + "_max_vocab"])
        assert (count, strong, flips) == (m["agreement"], m["strong"], m["strong_flip"])
        assert m["same_bits"] == sum(int(r[label + "_same_bits"]) for r in rows)
        for field in ["max4", "max_vocab"]:
            values = [float(r[f"{label}_{field}"]) for r in rows]
            q = quantiles(values, n=100, method="inclusive")
            assert m[field] == pytest.approx(
                {"median": q[49], "p95": q[94], "p99": q[98], "max": max(values)}
            )
    assert data["comparisons"]["exact_fullshape_kv"]["same_bits"] == 256
    assert data["comparisons"]["exact_fullshape_kv"]["max_vocab"]["max"] == 0
