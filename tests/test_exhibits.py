import json
from dataclasses import asdict
from fractions import Fraction
from xml.etree import ElementTree

import pytest

from examples.analysis import Measurements, construct, measure
from examples.reproduce import DOCS, exhibits


@pytest.fixture(scope="module")
def data() -> Measurements:
    return measure()


def test_paired_readouts(data: Measurements) -> None:
    readouts = data.readouts
    assert readouts.rows == 4096
    assert readouts.native_ties == 1680 and readouts.reference_ties == 0
    assert readouts.changes_on_native_ties == readouts.winner_changes == 760
    assert readouts.minimum_changes == 0 and readouts.maximum_changes == 1680
    assert data.reproduced_by_rounding == data.projected_scores == 16384


def test_margin_panel(data: Measurements) -> None:
    a, b = data.ordinary_first, data.ordinary_last
    assert (a.rows, b.rows) == (384, 384)
    assert a.margin_interaction == float(Fraction(-389, 384))
    assert b.margin_interaction == 4.275390625
    assert (a.decision_interaction, b.decision_interaction) == (-155 / 384, -46 / 384)
    assert (a.additive_mismatches, b.additive_mismatches) == (17, 34)
    assert b.decision_bounds == (-49 / 384, -43 / 384)


def test_inference_depends_on_unit_and_order(data: Measurements) -> None:
    first, last = data.history_first, data.history_last
    assert first.estimate == data.ordinary_first.margin_interaction
    assert last.estimate == data.ordinary_last.margin_interaction
    assert first.histories == last.histories == 8
    assert first.row_interval[1] < 0 < first.history_interval[1]
    assert last.row_interval[0] > last.history_interval[0] > 0


def test_schedule_and_paired_controls(data: Measurements) -> None:
    design = data.schedule
    assert design.arms == 16
    assert design.per_arm.rows == 4096 and design.per_arm.disagreements == 512
    assert design.per_arm.shortcut_on_disagreements == 0.5
    assert design.per_arm.best_fixed_accuracy == 0.9375
    assert design.exception_misses == 64
    assert (design.updates_without_conflicts, design.updates_without_shortcut_misses) == (
        64,
        96,
    )
    change = data.prefix_effect_last
    assert change.positive_gains == change.pairs == change.same_sign == 384
    assert change.both_directions == 0
    assert change.positive_mean == 9.669270833333334
    assert change.negative_mean == 9.458984375


def test_synthetic_cache_faults() -> None:
    case = construct()
    assert case.detected_corrupt_value and case.detected_padded_readout
    assert (
        case.clean_readout_position == case.native_prefix_slots + case.native_suffix_slots - 1
    )
    assert case.selected_positions == 43


def test_archived_outputs_are_reproducible(data: Measurements) -> None:
    for name, content in exhibits().items():
        assert (DOCS / name).read_bytes() == content.encode()
        if name.endswith(".svg"):
            root = ElementTree.fromstring(content)
            assert root.get("role") == "img"
            assert root.findtext("{*}title") and root.findtext("{*}desc")
        else:
            expected = {"measured": asdict(data), "constructed": asdict(construct())}
            assert json.loads(content) == json.loads(json.dumps(expected, allow_nan=False))
