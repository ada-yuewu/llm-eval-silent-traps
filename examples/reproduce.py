"""Rebuild or check every quantitative exhibit without a network connection."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from . import figures
from .analysis import construct, measure

DOCS = Path(__file__).resolve().parents[1] / "docs"


def exhibits() -> dict[str, str]:
    data = measure()
    results = {"measured": asdict(data), "constructed": asdict(construct())}
    return {
        "results.json": json.dumps(results, allow_nan=False, sort_keys=True, indent=2) + "\n",
        "figures/directions.svg": figures.directions(data.prefix_effect_last),
        "figures/readouts.svg": figures.readouts(data.readouts),
        "figures/intervals.svg": figures.intervals(data.history_first, data.history_last),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="replace tracked reports and charts")
    mode.add_argument("--check", action="store_true", help="fail on any difference")
    args = parser.parse_args()
    files = exhibits()
    if not args.write and not args.check:
        print(files["results.json"], end="")
        return
    for name, text in files.items():
        path = DOCS / name
        if args.write:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(text.encode("utf-8"))
        elif not path.is_file() or path.read_bytes() != text.encode("utf-8"):
            raise SystemExit(f"out of date: {name}")
        print("wrote" if args.write else "verified", name)


if __name__ == "__main__":
    main()
