"""Reduce complete stress runs. NumPy handles the unmasked vocabulary arrays."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

import numpy as np

from silent_traps.calibration import _Decision, _delta, _metrics, _read, _Reading

from .prompts import LETTERS, SEED, SIZES, generate

NATIVE = {
    "batch_1": "gold",
    "batch_4": "batch_4_fp32",
    "batch_8": "batch_8_fp32",
    "naive_rect_kv": "rect_fp32",
}
PATHS = ("gold", *NATIVE, "exact_fullshape_kv")
PAIRS = {
    **{p: (p, "gold") for p in PATHS[1:]},
    "native_4_vs_1": ("batch_4", "batch_1"),
    "native_8_vs_1": ("batch_8", "batch_1"),
    "native_8_vs_4": ("batch_8", "batch_4"),
}
BANDS = ("<0.25", "[0.25,0.5)", "[0.5,1)", ">=1")


def band(gap):
    return BANDS[int(gap >= 0.25) + int(gap >= 0.5) + int(gap >= 1)]


def stats(values):
    q = np.quantile(values, [0, 0.5, 0.95, 0.99, 1], method="linear")
    return dict(zip(("min", "median", "p95", "p99", "max"), map(float, q), strict=True))


def telemetry(folder):
    run = json.loads((folder / "complete.json").read_text())
    assert not run["dev"] and not run["tf32"] and run["dtype"] == "bfloat16"
    assert run["attention"] == "sdpa"
    assert run["peak_allocated_bytes"] < run["capacity_bytes"]
    assert run["peak_allocated_bytes"] - run["after_cleanup_bytes"] >= 2 * run["parameters"]
    with (folder / "thermal.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == run["sensor_samples"]
    assert max(int(r["temp_c"]) for r in samples) == run["peak_temp_c"] < 86
    assert max(int(r["used_mib"]) for r in samples) == run["peak_device_mib"]
    return run


def arrays(folder, name):
    meta = json.loads((folder / "complete.json").read_text())
    n = SIZES[name]
    data = (folder / "panel.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["panel_sha256"]
    rows = json.loads(data)
    assert meta["panel"] == name and meta["n"] == n == len(rows) and meta["seed"] == SEED
    assert len({tuple(r["ids"]) for r in rows}) == n
    assert {(r["split"], len(r["ids"]) - r["split"]) for r in rows} == {
        (meta["prefix"], meta["suffix"])
    }
    for r, (i, _, _, letter) in zip(rows, generate(name), strict=True):
        assert (r["item"], r["gold"]) == (i, letter)
    assert meta["batch"] == 8 and meta["square_causal_verified"] and meta["rect_mask_verified"]
    assert meta["candidates"] == [32, 33, 34, 35]
    assert set(meta["paths"]) == set(PATHS) | set(NATIVE.values())
    x = {p: np.load(folder / (p + ".npy"), mmap_mode="r") for p in meta["paths"]}
    with np.load(folder / "hidden.npz") as hs:
        h = {p: hs[p] for p in hs.files}
    assert x.keys() == h.keys()
    for p, v in x.items():
        assert v.shape == (n, meta["vocab"]) and v.dtype == np.float32 and np.isfinite(v).all()
        assert h[p].shape == h["gold"].shape and h[p].shape[0] == n and np.isfinite(h[p]).all()
        assert int((h[p] == h["gold"]).all(axis=1).sum()) == meta["same_hidden_rows"][p]
        if p in NATIVE:
            assert h[p].tobytes() == h[NATIVE[p]].tobytes()
            assert not (v.view("u4") & 65535).any()
    return meta, rows, x


def projection(native, projected):
    """Return a head change and the subset explained by resolving an exact top tie."""
    a, b = int(native.argmax()), int(projected.argmax())
    changed = int(a != b)
    resolved = int(
        changed and native[a] == native[b] and np.count_nonzero(projected == projected[b]) == 1
    )
    return changed, resolved


def read(x, c, y):
    # Stable softmax in float64, with an explicit target residual for the Brier score.
    a = int(x.argmax())
    gap = float(x[a]) - float(np.partition(x, -2)[-2])
    weights = np.exp(x.astype(np.float64) - float(x[a]))
    z = float(weights.sum())
    prob = weights / z
    mass = float(prob[c].sum())
    outside = float(prob[: c[0]].sum() + prob[c[-1] + 1 :].sum())
    assert abs(mass + outside - 1) < 2e-14
    prob[y] -= 1
    full = _Decision(
        a,
        gap,
        1 / z,
        a == y,
        float((prob * prob).sum()),
        float(x[a]) - float(x[y]) + float(np.log(z)),
    )
    # Share the stdlib choice scorer. Remap local indices to the original token IDs.
    choice = _read(x[c].tolist(), list(range(len(c))), c.index(y)).choice
    mapped = _Decision(
        c[choice.winner],
        choice.margin,
        choice.confidence,
        choice.correct,
        choice.brier,
        choice.nll,
    )
    return _Reading(full, mapped, outside), mass


def totals(rows, path, base):
    def values(key):
        return [r[path + "_" + key] for r in rows]

    reads = [r["_reads"][path] for r in rows]
    refs = [r["_reads"][base] for r in rows]
    result = dict(n=len(rows))
    for kind in ("full", "choice"):
        d = [getattr(x, kind) for x in reads]
        b = [getattr(x, kind) for x in refs]
        result[kind + "_flips"] = sum(x.winner != y.winner for x, y in zip(d, b, strict=True))
        result[kind + "_rate"] = result[kind + "_flips"] / len(rows) if rows else None
        result[kind + "_strict_flips"] = sum(
            x.winner != y.winner and x.margin > 0 and y.margin > 0
            for x, y in zip(d, b, strict=True)
        )
        result[kind + "_ties"] = sum(x.margin == 0 for x in d)
        result[kind + "_correct"] = sum(x.correct for x in d)
        for suffix in ("_head_flip", "_resolved"):
            result[kind + suffix] = sum(values(kind + suffix)) if path in NATIVE else 0
    result["offlist"] = sum(x.full.winner != x.choice.winner for x in reads)
    if rows:
        result["delta"] = asdict(_delta(_metrics(reads), _metrics(refs)))
    else:
        result["delta"] = None
    return result


def decimal_units(value, places):
    """Use a common decimal exponent without rounding the original float."""
    text = f"{Decimal(str(value)).scaleb(places):f}e-{places}"
    assert float(text) == float(value)
    return text


def reduce_panel(folder, key, name):
    meta, items, x = arrays(folder, name)
    c = meta["candidates"]
    records = []
    for i, item in enumerate(items):
        label = c[LETTERS.index(item["gold"])]
        r = dict(model=key, panel=name, item=i, label=item["gold"])
        reads = {}
        for path in PATHS:
            v = x[path][i]
            a, mass = read(v, c, label)
            reads[path] = a
            entries = dict(
                top=a.full.winner,
                gap=a.full.margin,
                top_logit=float(v[a.full.winner]),
                brier=a.full.brier,
                nll=a.full.nll,
                mass=mass,
                **dict(zip(LETTERS, v[c].tolist(), strict=True)),
            )
            if path in NATIVE:
                other = x[NATIVE[path]][i]
                entries["full_head_flip"], entries["full_resolved"] = projection(v, other)
                entries["choice_head_flip"], entries["choice_resolved"] = projection(
                    v[c], other[c]
                )
            r.update({path + "_" + k: z for k, z in entries.items()})
        for tag, (path, base) in PAIRS.items():
            a, b = x[path][i], x[base][i]
            diff = np.abs(a.astype(np.float64) - b)
            r[tag + "_max_vocab"] = float(diff.max())
            r[tag + "_same_bits"] = int(np.array_equal(a.view("u4"), b.view("u4")))
            if reads[path].full.winner != reads[base].full.winner:
                assert reads[base].full.margin <= 2 * r[tag + "_max_vocab"]
        r["_reads"] = reads
        records.append(r)

    readouts = {}
    for p in PATHS:
        a = [r["_reads"][p] for r in records]
        sums = totals(records, p, "gold")
        for k in (
            "delta",
            "full_flips",
            "choice_flips",
            "full_rate",
            "choice_rate",
            "full_strict_flips",
            "choice_strict_flips",
        ):
            del sums[k]
        readouts[p] = dict(
            **sums,
            metrics=asdict(_metrics(a)),
            margin=stats([s.full.margin for s in a]),
            mass=stats([r[p + "_mass"] for r in records]),
            winners=dict(Counter(str(s.full.winner) for s in a)),
            choices=dict(Counter(LETTERS[c.index(s.choice.winner)] for s in a)),
        )
    pairs = {}
    for tag, (p, b) in PAIRS.items():
        by_margin = {}
        for bucket in BANDS:
            subset = [r for r in records if band(r[b + "_gap"]) == bucket]
            group = totals(subset, p, b)
            group["same_bits"] = sum(r[tag + "_same_bits"] for r in subset)
            group["p99"] = (
                stats([r[tag + "_max_vocab"] for r in subset])["p99"] if subset else None
            )
            by_margin[bucket] = group
        pairs[tag] = dict(
            path=p,
            reference=b,
            **totals(records, p, b),
            certified=sum(r[b + "_gap"] > 2 * r[tag + "_max_vocab"] for r in records),
            strong_n=by_margin[">=1"]["n"],
            strong_flips=by_margin[">=1"]["full_flips"],
            same_bits=sum(r[tag + "_same_bits"] for r in records),
            max_vocab=stats([r[tag + "_max_vocab"] for r in records]),
            max4=stats(
                [max(abs(r[p + "_" + t] - r[b + "_" + t]) for t in LETTERS) for r in records]
            ),
            by_margin=by_margin,
        )
    for r in records:
        del r["_reads"]
        for path in PATHS:
            for field in ("mass", "brier"):
                key = path + "_" + field
                r[key] = decimal_units(r[key], 6)
    return dict(run=meta, readouts=readouts, comparisons=pairs), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(schema=1, seed=SEED, sizes=SIZES, models={})
    rows = []
    for key in ("L", "Q"):
        dest = args.runs / key
        report = dict(run=telemetry(dest), panels={})
        summary["models"][key] = report
        for name in SIZES:
            block, records = reduce_panel(dest / name, key, name)
            report["panels"][name] = block
            rows.extend(records)
            print(key, name, "margin", block["readouts"]["gold"]["margin"])
            for tag, m in block["comparisons"].items():
                print(
                    tag,
                    m["full_flips"],
                    m["choice_flips"],
                    m["strong_flips"],
                    m["same_bits"],
                    m["max_vocab"]["p99"],
                )
    table = args.out / "stress_panel_per_prompt.csv"
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report_file = args.out / "stress_panel_summary.json"
    text = json.dumps(summary, allow_nan=False, separators=(",", ":"))
    # All 99th percentiles share a decimal exponent. Verify numeric round-trip.
    text = re.sub(r'("p99":)([0-9.eE+-]+)', lambda m: m[1] + decimal_units(m[2], 3), text)
    assert json.loads(text) == json.loads(json.dumps(summary))
    report_file.write_text(text + "\n")
    sizes = [p.stat().st_size for p in (table, report_file)]
    print("CSV, JSON, combined bytes", *sizes, sum(sizes))
    assert sum(sizes) < 1_000_000


if __name__ == "__main__":
    main()
