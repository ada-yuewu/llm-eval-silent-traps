"""Command-line interface for JSON arrays and CSV files with a header."""

import argparse
import csv
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, fields
from pathlib import Path

from ._checks import finite
from .calibration import CalibrationPair, audit_calibration
from .cascade import audit_cascade, load_traces
from .gqa_interference import Intervention, audit_gqa
from .phantom_fix import Transition, audit_phantom_fix
from .readout import compare_readouts

Row = dict[str, object]


def _unique(pairs: list[tuple[str, object]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def _rows(path: Path, columns: set[str]) -> Iterator[Row]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream, strict=True)
            names = reader.fieldnames or []
            if len(names) != len(columns) or set(names) != columns:
                raise ValueError(f"expected CSV header {sorted(columns)}")
            for record in reader:
                if None in record or None in record.values():
                    raise ValueError("wrong number of CSV fields")
                yield dict(record)
        elif path.suffix.lower() == ".json":
            data = json.load(stream, object_pairs_hook=_unique)
            if not isinstance(data, list):
                raise ValueError("expected a JSON array of objects")
            for item in data:
                if not isinstance(item, dict) or set(item) != columns:
                    raise ValueError(f"expected JSON fields {sorted(columns)}")
                yield item
        else:
            raise ValueError("provide a .json or .csv file")


def _string(v: object) -> str:
    if not isinstance(v, str):
        raise ValueError("IDs and states must be strings")
    return v


def _score(v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float | str):
        raise ValueError("expected a numeric score")
    return finite(float(v))


def _pass(v: object) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise ValueError("expected a true or false outcome")


def _vector(v: object) -> list[float]:
    if isinstance(v, str):
        v = json.loads(v)
    if not isinstance(v, list):
        raise ValueError("expected a JSON array of scores")
    return [_score(x) for x in v]


def _calibration_pair(row: Row) -> CalibrationPair:
    label = row["label"]
    if isinstance(label, str) and label.isascii() and label.isdecimal():
        label = int(label)
    ids = row["candidates"]
    if isinstance(ids, str):
        ids = json.loads(ids)
    if isinstance(label, bool) or not isinstance(label, int) or not isinstance(ids, list):
        raise ValueError("expected an integer label and a JSON array of candidate IDs")
    return CalibrationPair(label, ids, _vector(row["reference"]), _vector(row["native"]))


def _unit(r: Row) -> Intervention:
    return Intervention(
        _string(r["cluster_id"]),
        _string(r["item_id"]),
        _score(r["target_inject"]),
        _score(r["target_restore"]),
        _score(r["complement_inject"]),
        _score(r["complement_restore"]),
        _score(r["joint_inject"]),
        _score(r["joint_restore"]),
        _pass(r["target_pass"]),
        _pass(r["joint_pass"]),
    )


def _run(args: argparse.Namespace) -> Row:
    if args.command == "cascade-audit":
        return audit_cascade(load_traces(args.input))
    if args.command == "demo":
        cases = [Transition(str(i), "swapped", "degenerate_a") for i in range(10)]
        units = [
            Intervention("a", "x", 2, 2, -1, 1, 0, 2, True, False),
            Intervention("b", "x", 2, 2, -1, 1, 2, 4, False, True),
        ]
        return {
            "phantom-fix": asdict(audit_phantom_fix(cases, draws=500)),
            "gqa-audit": asdict(audit_gqa(units, draws=500)),
            "readout-audit": asdict(compare_readouts([([1, 1], [0.99, 1.01])])),
        }
    if args.command == "calibration-audit":
        data = _rows(args.input, {f.name for f in fields(CalibrationPair)})
        return asdict(audit_calibration(_calibration_pair(r) for r in data))
    if args.command == "readout-audit":
        data = _rows(args.input, {"native", "reference"})
        return asdict(
            compare_readouts((_vector(r["native"]), _vector(r["reference"])) for r in data)
        )
    if args.command == "phantom-fix":
        data = _rows(args.input, {f.name for f in fields(Transition)})
        transitions = (
            Transition(_string(r["item_id"]), _string(r["pre_state"]), _string(r["post_state"]))
            for r in data
        )
        return asdict(
            audit_phantom_fix(
                transitions, target_error=args.target_error, draws=args.draws, seed=args.seed
            )
        )
    data = _rows(args.input, {f.name for f in fields(Intervention)})
    return asdict(
        audit_gqa((_unit(r) for r in data), draws=args.draws, seed=args.seed, welch=args.welch)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Write a single machine-readable report. Invalid input exits with status 2."""
    parser = argparse.ArgumentParser(prog="python -m silent_traps", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="run three constructed examples")
    cascade = commands.add_parser("cascade-audit", help="compare complete greedy trajectories")
    cascade.add_argument("input", type=Path, help="one trajectory per JSON line")
    for name, description in [
        ("phantom-fix", "track failure-mode substitutions"),
        ("gqa-audit", "measure paired non-additivity"),
        ("calibration-audit", "compare paired calibration and margin-stratified flips"),
        ("readout-audit", "compare ordered score vectors"),
    ]:
        sub = commands.add_parser(name, help=description)
        sub.add_argument("input", type=Path, help="JSON array or CSV file with column names")
        if name in ("phantom-fix", "gqa-audit"):
            sub.add_argument("--draws", type=int, default=5000)
            sub.add_argument("--seed", type=int, default=0)
        if name == "phantom-fix":
            sub.add_argument("--target-error", default="swapped")
        if name == "gqa-audit":
            sub.add_argument("--welch", action="store_true", help="add fixed-strata interval")
    args = parser.parse_args(argv)
    try:
        json.dump(_run(args), sys.stdout, allow_nan=False, sort_keys=True, indent=2)
        print()
    except (OSError, ValueError, ArithmeticError, csv.Error) as exc:
        parser.error(str(exc))
    return 0
