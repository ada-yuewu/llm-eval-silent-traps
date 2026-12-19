"""Deterministic trajectory fixtures for strict paired audits."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from silent_traps import Trace, audit_cascade
from silent_traps.cascade import PATHS, answer, band, load_traces, pair, unique
from silent_traps.cli import main


def sample() -> Trace:
    return Trace(
        1,
        "L",
        "000",
        PATHS[0],
        4,
        "a" * 64,
        "2" * 64,
        1,
        0,
        0,
        [],
        8,
        0,
        [8, 128009],
        [1.0, 0.0],
        "eos",
        "Final Answer: 4",
    )


def panel() -> list[Trace]:
    traces = []
    for p in PATHS:
        for j in range(256):
            group, slot = divmod(j, 8)
            batch = 1 if p in PATHS[:2] else 8
            if p == PATHS[-1]:
                group = (group - slot - 1) % 32
            mates = [
                ((group + k + 1) % 32 if p == PATHS[-1] else group) * 8 + k for k in range(8)
            ]
            drift = j == 1 and p == PATHS[2]
            traces.append(
                replace(
                    sample(),
                    id=f"{j:03}",
                    path=p,
                    batch=batch,
                    group=j if batch == 1 else group,
                    slot=0 if batch == 1 else slot,
                    mates=[] if batch == 1 else [f"{k:03}" for k in mates if k != j],
                    ids=[6, 128009] if drift else [8, 128009],
                    text="Final Answer: 8" if drift else "Final Answer: 4",
                )
            )
    return traces


def test_trajectory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = panel()
    f = tmp_path / "traces.jsonl"
    f.write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows))
    r = audit_cascade(load_traces(f))
    assert main(["cascade-audit", str(f)]) == 0
    assert json.loads(capsys.readouterr().out) == r
    assert r["comparisons"][1]["rw"] == 1
    assert r["comparisons"][0]["flip_per_div_valid"] is None
    assert r["comparisons"][-1]["wr"] == 1
    with pytest.raises(ValueError):
        audit_cascade([*rows, rows[0]])
    with pytest.raises(ValueError):
        audit_cascade(rows[:-1])
    f.write_text("{}\n")
    with pytest.raises(SystemExit):
        main(["cascade-audit", str(f)])
    with pytest.raises(ValueError):
        unique([("x", 1), ("x", 2)])


def test_integer_and_censoring() -> None:
    a = sample()
    assert answer("Final Answer: -03\n") == -3
    assert answer("Final Answer: 7\nFinal Answer: 8") is None
    assert answer("Final Answer: 4 cents") is None
    assert band(None) == "absent"
    b = replace(a, ids=[8, 2, 128009], margins=[1.0, 0.0, 0.25])
    assert pair(a, b)["t_star"] == 1
    assert pair(a, b)["answer_flip"] is False
    assert pair(a, replace(b, text="missing"))["answer_flip"] is None
    assert (
        pair(replace(a, gold=9), replace(b, gold=9, text="Final Answer: 6"))["transition"]
        == "ww"
    )
    assert replace(a, ids=[5] * 160, margins=[0.0] * 160, stop="limit").stop == "limit"
    for invalid in [[128001, 128009], [8, 9], [-1, 128009]]:
        with pytest.raises(ValueError):
            replace(a, ids=invalid)
    with pytest.raises(ValueError):
        replace(a, margins=[0.0, float("nan")])
    with pytest.raises(ValueError):
        pair(a, replace(a, text="other"))
    with pytest.raises(ValueError):
        replace(a, mates=["003"])
    with pytest.raises(ValueError):
        audit_cascade([replace(a, pad_left=1)])
    with pytest.raises(ValueError):
        audit_cascade([])
