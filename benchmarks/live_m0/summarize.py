"""CPU reduction of saved, unmasked full-vocabulary scores into portable tables."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from prompts import COUNT, LETTERS, SEED, generate


def stats(values):
    q = np.quantile(np.asarray(values, dtype=np.float64), [0.5, 0.95, 0.99, 1], method="linear")
    return dict(zip(("median", "p95", "p99", "max"), map(float, q), strict=True))


def rank(x):
    # First maximum in vocabulary order, including when two winners tie.
    first = int(x.argmax())
    rest = x.copy()
    rest[first] = -np.inf
    second = int(rest.argmax())
    return first, second, float(x[first]) - float(x[second])


def readout(x, candidates):
    first, second, margin = rank(x)
    options = x[candidates]
    best, _, gap = rank(options)
    return dict(
        top1=first,
        top2=second,
        logit1=float(x[first]),
        logit2=float(x[second]),
        margin=margin,
        offlist=int(first not in candidates),
        full_tie=int(margin == 0),
        choice=LETTERS[best],
        option_tie=int(gap == 0),
        **{letter: float(v) for letter, v in zip(LETTERS, options, strict=True)},
    )


def compare(x, ref, a, b, candidates):
    # Score the reference winner against the strongest competing token.
    winner = b["top1"]
    competitor = a["top2"] if a["top1"] == winner else a["top1"]
    gap = float(x[winner]) - float(x[competitor])
    pair = float(x[winner]) - float(x[b["top2"]])
    diff = np.abs(x.astype(np.float64) - ref)
    flip = int(a["top1"] != winner)
    strong = int(b["margin"] >= 1)
    return dict(
        max4=float(diff[candidates].max()),
        max_vocab=float(diff.max()),
        flip=flip,
        strong_flip=strong * flip,
        strong=strong,
        choice_flip=int(a["choice"] != b["choice"]),
        strict_reversal=int(b["margin"] > 0 and gap < 0),
        top_pair_reversal=int(b["margin"] > 0 and pair < 0),
        tie_status_change=int((gap == 0) != (b["margin"] == 0)),
        margin_drift=abs(a["margin"] - b["margin"]),
        same_bits=int(np.array_equal(x.view("u4"), ref.view("u4"))),
    )


def summarize(path, key):
    raw = path / key
    meta = json.loads((raw / "complete.json").read_text())
    assert meta["n"] == COUNT and meta["seed"] == SEED and meta["rect_mask_verified"]
    assert meta["peak_temp_c"] < 86
    assert meta["peak_allocated_bytes"] < meta["capacity_bytes"]
    # Emptying the allocator cache leaves live runtime workspaces. Verify a
    # drop at least as large as the entire dense model, and retain the residual.
    assert meta["peak_allocated_bytes"] - meta["after_cleanup_bytes"] >= 2 * meta["parameters"]
    assert meta["square_causal_verified"]
    with (raw / "thermal.csv").open() as thermal:
        samples = list(csv.DictReader(thermal))
    assert len(samples) == meta["sensor_samples"]
    assert max(int(r["temp_c"]) for r in samples) == meta["peak_temp_c"]
    assert max(int(r["used_mib"]) for r in samples) == meta["peak_device_mib"]
    panel_bytes = (raw / "panel.json").read_bytes()
    assert hashlib.sha256(panel_bytes).hexdigest() == meta["panel_sha256"]
    panel = json.loads(panel_bytes)
    assert len({r["sha256"] for r in panel}) == COUNT
    assert all(
        (r["item"], r["gold"]) == (i, g)
        for r, (i, _, _, g) in zip(panel, generate(), strict=True)
    )
    assert {(r["split"], len(r["ids"]) - r["split"]) for r in panel} == {
        (meta["prefix"], meta["suffix"])
    }
    batch = meta["batch"]
    comparisons = {
        "native_1_vs_gold": ("batch_1", "gold"),
        "native_4_vs_1": ("batch_4", "batch_1"),
        "native_4_vs_gold": ("batch_4", "gold"),
        "fixed_head_4_vs_gold": ("batch_4_fp32", "gold"),
        "naive_rect_kv": ("naive_rect_kv", "gold"),
        "rect_fp32": ("rect_fp32", "gold"),
        "exact_fullshape_kv": ("exact_fullshape_kv", "gold"),
        "prefix_only_rect": ("prefix_only_rect", "gold"),
        "prefix_only_fullshape": ("prefix_only_fullshape", "gold"),
    }
    if batch == 8:
        comparisons.update(
            native_8_vs_1=("batch_8", "batch_1"),
            native_8_vs_4=("batch_8", "batch_4"),
            native_8_vs_gold=("batch_8", "gold"),
            fixed_head_8_vs_gold=("batch_8_fp32", "gold"),
        )
    else:
        assert batch == 4 and "oom_batch_8" in meta
    scores = {name: np.load(raw / (name + ".npy"), mmap_mode="r") for name in meta["paths"]}
    assert set(scores) == {s for pair in comparisons.values() for s in pair}
    assert all(
        x.shape == (COUNT, meta["vocab"]) and x.dtype == np.float32 and np.isfinite(x).all()
        for x in scores.values()
    )
    with np.load(raw / "hidden.npz") as hs:
        assert set(hs.files) == set(scores)
        gold = hs["gold"]
        same = {name: (hs[name] == gold).all(axis=1).astype(int) for name in hs.files}
        assert meta["same_hidden_rows"] == {k: int(v.sum()) for k, v in same.items()}
        assert np.array_equal(gold, hs["batch_1"])
        assert np.array_equal(hs["rect_fp32"], hs["naive_rect_kv"])
    cand = meta["candidates"]
    assert sorted(set(cand)) == cand and len(cand) == 4
    records = []
    counts = {name: Counter() for name in scores}
    observations = {name: [] for name in comparisons}
    for i, r in enumerate(panel):
        entry = dict(model=meta["model"], item=i, gold_letter=r["gold"])
        reads = {k: readout(x[i], cand) for k, x in scores.items()}
        for name, result in reads.items():
            entry.update({f"{name}_{k}": v for k, v in result.items()})
            entry[name + "_same_hidden"] = int(same[name][i])
            counts[name].update({k: result[k] for k in ("offlist", "full_tie", "option_tie")})
            counts[name]["choice_correct"] += int(result["choice"] == r["gold"])
            counts[name]["full_correct"] += int(
                result["top1"] == cand[LETTERS.index(r["gold"])]
            )
        for label, (a, b) in comparisons.items():
            obs = compare(scores[a][i], scores[b][i], reads[a], reads[b], cand)
            observations[label].append(obs)
            # Both path margins are already exported exactly.
            entry.update(
                {
                    # Use a common exponent for the full-vocabulary drift column.
                    # Decimal shifts preserve each original float on CSV round trip.
                    f"{label}_{k}": f"{Decimal(str(v)).scaleb(6):f}e-6"
                    if k == "max_vocab" and v
                    else v
                    for k, v in obs.items()
                    if k not in {"margin_drift", "strong"}
                }
            )
        records.append(entry)
    metrics = {}
    for label, obs in observations.items():
        metric = {
            k: stats([r[k] for r in obs])
            if k in ("max4", "max_vocab", "margin_drift")
            else sum(r[k] for r in obs)
            for k in obs[0]
        }
        metric["agreement"] = COUNT - metric["flip"]
        metric["path"], metric["reference"] = comparisons[label]
        metrics[label] = metric
    readouts = {}
    for name, count in counts.items():
        readouts[name] = {
            **count,
            "offlist_rate": count["offlist"] / COUNT,
            "option_tie_rate": count["option_tie"] / COUNT,
            "full_tie_rate": count["full_tie"] / COUNT,
        }
    return dict(run=meta, readouts=readouts, comparisons=metrics), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    summary = dict(schema=1, seed=SEED, n_per_model=COUNT, models={})
    all_rows = []
    for key in ("L", "Q"):
        result, rows = summarize(args.runs, key)
        summary["models"][key] = result
        all_rows.extend(rows)
        print(key, result["run"]["seconds"], result["run"]["peak_temp_c"])
        for name, m in result["comparisons"].items():
            print(name, m["agreement"], m["strong_flip"], m["same_bits"], m["max4"])
        for name in ("gold", "batch_1"):
            print(name, result["readouts"][name])
    header = list(dict.fromkeys(k for r in all_rows for k in r))
    table = args.out / "live_m0_per_prompt.csv"
    report = args.out / "live_m0_summary.json"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    report.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    print("CSV and JSON bytes", table.stat().st_size, report.stat().st_size)
    assert table.stat().st_size + report.stat().st_size < 1_000_000


if __name__ == "__main__":
    main()
