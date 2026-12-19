"""Recompute all paired comparisons from locally collected audit rows."""

import csv
import json
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from silent_traps.cascade import Trace, load_traces, reduce_traces


def reduce_files(paths: list[Path], dest: Path) -> None:
    traces = [t for path in paths for t in load_traces(path)]
    summary, pairs = reduce_traces(traces)
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(pairs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    (dest / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    with (dest / "traces.jsonl").open("w", encoding="utf-8") as f:
        for x in sorted(traces, key=order):
            f.write(encode(x) + "\n")


def encode(x: Trace) -> str:
    """Store margins with a common exponent and preserve exact float round trips."""
    row = asdict(x)
    values = row.pop("margins")
    head = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    nums = ",".join(format(Decimal(str(n)).scaleb(3), "f") + "e-3" for n in values)
    text = head[:-1] + ',"margins":[' + nums + "]}"
    assert json.loads(text) == asdict(x)
    return text


def order(t: Trace) -> tuple[str, str, str]:
    return t.model, t.id, t.path


if __name__ == "__main__":
    import sys

    reduce_files([Path(s) for s in sys.argv[2:]], Path(sys.argv[1]))
