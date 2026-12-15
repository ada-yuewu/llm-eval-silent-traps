"""Replay each exported pair and stratum with no array or model dependencies."""

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median, quantiles
from typing import Any

import pytest

from silent_traps import CalibrationPair, audit_calibration

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
TABLE = DATA / "stress_panel_per_prompt.csv"
REPORT = DATA / "stress_panel_summary.json"
SIZES = {"hard_borderline": 256, "weak_format_offlist": 128}
PATHS = ("gold", "batch_1", "batch_4", "batch_8", "naive_rect_kv", "exact_fullshape_kv")
BINS = ("<0.25", "[0.25,0.5)", "[0.5,1)", ">=1")
LETTERS = "ABCD"
Row = dict[str, str]


@dataclass
class Outcome:
    winner: int
    gap: float
    right: bool
    confidence: float
    brier: float
    nll: float


def scores(values: list[Outcome]) -> dict[str, float]:
    residuals: list[list[float]] = [[] for _ in range(10)]
    for x in values:
        residuals[min(9, math.floor(10 * x.confidence))].append(x.right - x.confidence)
    return dict(
        accuracy=fmean(v.right for v in values),
        ece=sum(abs(sum(b)) for b in residuals) / len(values),
        brier=fmean(v.brier for v in values),
        nll=fmean(v.nll for v in values),
    )


def options(row: Row, path: str) -> list[float]:
    return [float(row[path + "_" + c]) for c in LETTERS]


def outcomes(row: Row, path: str) -> dict[str, Outcome]:
    prefix = path + "_"
    v = options(row, path)
    label = LETTERS.index(row["label"])
    top = int(row[prefix + "top"])
    top_score = float(row[prefix + "top_logit"])
    gap = float(row[prefix + "gap"])
    mass = float(row[prefix + "mass"])
    nll = float(row[prefix + "nll"])
    assert gap >= 0 and top_score >= max(v)
    w = v.index(max(v))
    assert top == 32 + w or top not in range(32, 36)
    if top == 32 + w:
        assert top_score == v[w]
    z = sum(math.exp(x) for x in v)
    probs = [math.exp(x) / z for x in v]
    assert 0 < mass <= 1 and nll == pytest.approx(-math.log(probs[label] * mass), abs=1e-12)
    conf = math.exp(top_score - v[label] - nll)
    assert 0 < conf <= 1 + 1e-14
    return {
        "full": Outcome(top, gap, top == label + 32, conf, float(row[prefix + "brier"]), nll),
        "choice": Outcome(
            32 + w,
            v[w] - sorted(v)[-2],
            w == label,
            probs[w],
            sum((p - (j == label)) ** 2 for j, p in enumerate(probs)),
            -math.log(probs[label]),
        ),
    }


def check_stats(data: list[float], expected: dict[str, float]) -> None:
    p = quantiles(data, n=100, method="inclusive") if len(data) > 1 else data * 99
    assert expected == pytest.approx(
        dict(min=min(data), median=median(data), p95=p[94], p99=p[98], max=max(data)), abs=1e-12
    )


def check_pair(
    rows: list[Row],
    decisions: dict[str, list[dict[str, Outcome]]],
    tag: str,
    result: dict[str, Any],
) -> None:
    path, base = result["path"], result["reference"]
    a, b = decisions[path], decisions[base]
    drift = [float(r[tag + "_max_vocab"]) for r in rows]
    four = [
        max(abs(x - y) for x, y in zip(options(r, path), options(r, base), strict=True))
        for r in rows
    ]
    assert all(0 <= lo <= hi for lo, hi in zip(four, drift, strict=True))
    check_stats(drift, result["max_vocab"])
    check_stats(four, result["max4"])
    assert result["certified"] == sum(
        x["full"].gap > 2 * d for x, d in zip(b, drift, strict=True)
    )
    assert result["strong_n"] == result["by_margin"][">=1"]["n"]
    assert result["strong_flips"] == result["by_margin"][">=1"]["full_flips"]
    assert tuple(result["by_margin"]) == BINS
    strata: dict[str, list[int]] = {key: [] for key in BINS}
    for i, ref in enumerate(b):
        gap = ref["full"].gap
        strata[BINS[sum(gap >= t for t in (0.25, 0.5, 1))]].append(i)
        if a[i]["full"].winner != ref["full"].winner:
            assert gap <= 2 * drift[i]
    for key, idx in {"all": list(range(len(a))), **strata}.items():
        sub = result if key == "all" else result["by_margin"][key]
        assert sub["n"] == len(idx)
        assert sub["same_bits"] == sum(int(rows[i][tag + "_same_bits"]) for i in idx)
        assert sub["offlist"] == sum(a[i]["full"].winner != a[i]["choice"].winner for i in idx)
        if key != "all" and idx:
            ds = [drift[i] for i in idx]
            p99 = quantiles(ds, n=100, method="inclusive")[98] if len(ds) > 1 else ds[0]
            assert sub["p99"] == pytest.approx(p99, abs=1e-12)
        for kind in ("full", "choice"):
            left, right = [a[i][kind] for i in idx], [b[i][kind] for i in idx]
            changed = [(x, y) for x, y in zip(left, right, strict=True) if x.winner != y.winner]
            assert sub[kind + "_flips"] == len(changed)
            assert sub[kind + "_strict_flips"] == sum(
                x.gap > 0 and y.gap > 0 for x, y in changed
            )
            assert sub[kind + "_rate"] == (len(changed) / len(idx) if idx else None)
            assert sub[kind + "_ties"] == sum(x.gap == 0 for x in left)
            assert sub[kind + "_correct"] == sum(x.right for x in left)
            for suffix in ("head_flip", "resolved"):
                col = kind + "_" + suffix
                assert sub[col] == sum(int(rows[i].get(path + "_" + col, "0")) for i in idx)
            if not idx:
                assert sub["delta"] is None and sub["p99"] is None
                continue
            ar, br = scores(left), scores(right)
            assert sub["delta"][kind] == pytest.approx(
                {k: v - br[k] for k, v in ar.items()}, abs=2e-12
            )
        if idx:
            dmass = fmean(
                float(rows[i][base + "_mass"]) - float(rows[i][path + "_mass"]) for i in idx
            )
            assert sub["delta"]["offlist_mass"] == pytest.approx(dmass, abs=2e-14)
            other = sum(b[i]["full"].winner != b[i]["choice"].winner for i in idx)
            assert sub["delta"]["offlist_rate"] == pytest.approx(
                (sub["offlist"] - other) / len(idx)
            )


@pytest.mark.parametrize("model", ["L", "Q"])
@pytest.mark.parametrize("name", list(SIZES))
def test_stress_panel(model: str, name: str) -> None:
    summary = json.loads(REPORT.read_text())
    assert summary["seed"] == 20261213 and summary["sizes"] == SIZES
    assert set(summary["models"]) == {"L", "Q"}
    assert TABLE.stat().st_size + REPORT.stat().st_size < 1_000_000
    block = summary["models"][model]
    assert block["run"]["tf32"] is False and block["run"]["peak_temp_c"] < 86
    info = block["panels"][name]
    n = SIZES[name]
    assert info["run"]["n"] == n and info["run"]["candidates"] == [32, 33, 34, 35]
    assert info["run"]["rect_mask_verified"] and info["run"]["square_causal_verified"]
    with TABLE.open(newline="") as f:
        all_rows = list(csv.DictReader(f))
    assert len(all_rows) == 768
    rows = [r for r in all_rows if (r["model"], r["panel"]) == (model, name)]
    assert [int(r["item"]) for r in rows] == list(range(n))
    assert Counter(r["label"] for r in rows) == dict.fromkeys(LETTERS, n // 4)
    readings = {p: [outcomes(r, p) for r in rows] for p in PATHS}
    assert set(info["readouts"]) == set(PATHS)
    for p, values in readings.items():
        path_data = info["readouts"][p]
        m = path_data["metrics"]
        mass = [float(r[p + "_mass"]) for r in rows]
        check_stats(mass, path_data["mass"])
        check_stats([x["full"].gap for x in values], path_data["margin"])
        assert m["offlist_mass"] == pytest.approx(1 - fmean(mass), abs=2e-14)
        assert path_data["winners"] == Counter(str(x["full"].winner) for x in values)
        assert path_data["choices"] == Counter(LETTERS[x["choice"].winner - 32] for x in values)
        off = sum(x["full"].winner != x["choice"].winner for x in values)
        assert off == path_data["offlist"] and m["offlist_rate"] == off / n
        for kind in ("full", "choice"):
            d = [x[kind] for x in values]
            assert m[kind] == pytest.approx(scores(d), abs=2e-12)
            assert path_data[kind + "_correct"] == sum(x.right for x in d)
            assert path_data[kind + "_ties"] == sum(x.gap == 0 for x in d)
            assert path_data[kind + "_resolved"] <= path_data[kind + "_ties"]
            assert path_data[kind + "_resolved"] <= path_data[kind + "_head_flip"]
    pairs = info["comparisons"]
    assert set(pairs) == {*PATHS[1:], "native_4_vs_1", "native_8_vs_1", "native_8_vs_4"}
    for tag, pair in pairs.items():
        check_pair(rows, readings, tag, pair)
        p, b = pair["path"], pair["reference"]
        projected = audit_calibration(
            CalibrationPair(LETTERS.index(r["label"]), range(4), options(r, b), options(r, p))
            for r in rows
        )
        assert projected.overall.choice_flips == pair["choice_flips"]
        assert projected.delta.choice.ece == pytest.approx(
            pair["delta"]["choice"]["ece"], abs=1e-13
        )
    exact = pairs["exact_fullshape_kv"]
    assert exact["same_bits"] == n and exact["max_vocab"]["max"] == 0
    assert exact["full_flips"] == exact["choice_flips"] == 0
    assert readings["gold"] == readings["exact_fullshape_kv"]
