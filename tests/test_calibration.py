"""Closed-form checks for paired calibration, including CLI validation."""

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest

from silent_traps import CalibrationPair, FlipRates, Scores, audit_calibration
from silent_traps.cli import main

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"


def test_uniform_offlist_and_conditional_outcomes() -> None:
    row = CalibrationPair(1, [2, 1], [0] * 4, [-1000, 1000, 0, 0])
    audit = audit_calibration(iter([row]))
    base = audit.reference
    assert base.full == Scores(0, 0.75, 0.25, math.log(4))
    assert base.choice == Scores(1, 0.5, 0.5, math.log(2))
    assert base.offlist_mass == 0.5 and base.offlist_rate == 1
    assert audit.native.full == audit.native.choice == Scores(1, 0, 0, 0)
    assert audit.delta.full == Scores(1, -0.75, -0.25, -math.log(4))
    assert audit.delta.choice == Scores(0, -0.5, -0.5, -math.log(2))
    assert audit.delta.offlist_mass == -0.5 and audit.delta.offlist_rate == -1
    assert audit.overall == audit.by_margin["<0.5"] == FlipRates(1, 1, 0, 1, 0)
    assert audit.by_margin[">=1"] == FlipRates(0, 0, 0, None, None)


def test_reference_cutoffs_and_denominators() -> None:
    gaps = [0, 0.25, 0.49999999, 0.5, 0.9999999, 1, 30]
    rows = [CalibrationPair(0, [0, 1], [gap, 0], [0, 2]) for gap in gaps]
    rows.append(CalibrationPair(0, [1, 0], [1, 0], [0, 0]))
    report = audit_calibration(rows)
    assert report.by_margin == {
        "<0.5": FlipRates(3, 3, 3, 1, 1),
        "[0.5,1)": FlipRates(2, 2, 2, 1, 1),
        ">=1": FlipRates(3, 2, 2, 2 / 3, 2 / 3),
    }
    assert report.overall == FlipRates(8, 7, 7, 7 / 8, 7 / 8)
    assert report.reference.offlist_mass == 0
    assert report.delta.choice == report.delta.full


def test_ece_groups_residuals_and_weights_by_count() -> None:
    # Two cases share a bin, one in a different bin. Opposite signs cancel within bins.
    def trial(p: float, y: int) -> CalibrationPair:
        x = [math.log(p), math.log(1 - p)]
        return CalibrationPair(y, [0, 1], x, x)

    report = audit_calibration([trial(0.51, 0), trial(0.56, 1), trial(0.87, 0)])
    metrics = report.reference.full
    assert metrics.ece == pytest.approx((0.07 + 0.13) / 3)
    assert metrics.brier == pytest.approx(2 * (0.49**2 + 0.56**2 + 0.13**2) / 3)
    assert metrics.nll == pytest.approx(-math.log(0.51 * 0.44 * 0.87) / 3)
    assert report.delta.full == Scores(0, 0, 0, 0)


def test_numerics_and_tie_policy() -> None:
    # A finite loss even when the correct class probability underflows to zero.
    row = CalibrationPair(2, [2, 1], [1000, 500, -1000], [-1000, 0, 0])
    report = audit_calibration([row])
    assert report.reference.full.nll == 2000 and report.reference.choice.nll == 1500
    assert report.reference.full.brier == 2
    assert report.native.choice.accuracy == 0 and report.native.full.accuracy == 0
    assert report.overall.choice_flips == 0
    assert report.by_margin[">=1"].full_flips == 1
    big = audit_calibration([CalibrationPair(0, [0, 1], [1e30, 1e30], [-1e30, -1e30])])
    assert big.native.full.nll == math.log(2) and big.delta.full.nll == 0
    tiny = audit_calibration([CalibrationPair(0, [0, 1], [0, 0, -80], [0, 0, -80])])
    assert tiny.reference.offlist_mass > 0


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [CalibrationPair(0, [0], [0], [0])],
        [CalibrationPair(0, [0, 0], [0, 1], [1, 2])],
        [CalibrationPair(0, [0, 1], [0, 1], [1])],
        [CalibrationPair(0, [0, 2], [0, 1], [1, 2])],
        [CalibrationPair(1, [-1, 1], [0, 1], [1, 2])],
        [CalibrationPair(2, [0, 1], [0, 1, 0], [1, 2, 3])],
        [CalibrationPair(True, [0, 1], [0, 1], [1, 2])],
        [CalibrationPair(1, [False, 1], [0, 1], [1, 2])],
        [CalibrationPair(1, [0, 1], [math.nan, 1], [1, 2])],
        [CalibrationPair(1, [0, 1], [0, 1], [math.inf, 2])],
        [
            CalibrationPair(1, [0, 1], [0, 1], [1, 2]),
            CalibrationPair(1, [0, 1], [0] * 3, [1] * 3),
        ],
    ],
)
def test_reject_invalid_data(rows: list[CalibrationPair]) -> None:
    with pytest.raises(ValueError):
        audit_calibration(rows)


def test_cli_both_formats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixture = DATA / "calibration.json"
    raw = json.loads(fixture.read_text())
    report = audit_calibration(CalibrationPair(**r) for r in raw)
    assert report.overall == FlipRates(3, 2, 1, 2 / 3, 1 / 3)
    table = tmp_path / "scores.csv"
    with table.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(raw[0]))
        writer.writeheader()
        writer.writerows(raw)
    for path in (fixture, table):
        assert main(["calibration-audit", str(path)]) == 0
        assert json.loads(capsys.readouterr().out) == asdict(report)


@pytest.mark.parametrize("value", [True, 1.5, "one", None, {}])
def test_invalid_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: object
) -> None:
    fixture = tmp_path / "rows.json"
    fixture.write_text(
        json.dumps([dict(label=value, candidates=[0, 1], reference=[0, 1], native=[1, 2])])
    )
    with pytest.raises(SystemExit) as err:
        main(["calibration-audit", str(fixture)])
    result = capsys.readouterr()
    assert not result.out and "Traceback" not in result.err and err.value.code == 2
