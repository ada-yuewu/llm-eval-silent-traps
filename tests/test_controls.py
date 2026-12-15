import math

import pytest

from silent_traps import (
    Observation,
    RuleCase,
    audit_directions,
    audit_histories,
    audit_shortcuts,
)


def test_every_fixed_rule_looks_strong_on_easy_cases() -> None:
    result = audit_shortcuts(
        [
            RuleCase("x", "x", "x", 14),
            RuleCase("x", "x", "y"),
            RuleCase("y", "x", "y"),
        ]
    )
    assert result.rows == 16
    assert result.disagreements == 2
    assert result.best_fixed_accuracy == 15 / 16
    assert result.shortcut_on_disagreements == 0.5


def test_frequency_weights_equal_expanded_rows() -> None:
    compressed = audit_shortcuts([RuleCase("a", "b", "a", 4), RuleCase("x", "b", "c")])
    expanded = audit_shortcuts([RuleCase("a", "b", "a")] * 4 + [RuleCase("x", "b", "c")])
    assert compressed == expanded
    assert compressed.shortcut_accuracy == 0
    assert compressed.alternate_accuracy == compressed.best_fixed_accuracy == 4 / 5
    assert compressed.neither_correct == 1


def test_no_disagreement_is_undefined() -> None:
    result = audit_shortcuts([RuleCase("x", "x", "x")])
    assert result.shortcut_on_disagreements is None


@pytest.mark.parametrize(
    "cases",
    [
        [],
        [RuleCase("x", " ", "a")],
        [RuleCase("x", "y", "z", 0)],
        [RuleCase("x", "y", "z", True)],
    ],
)
def test_bad_rule_cases(cases: list[RuleCase]) -> None:
    with pytest.raises(ValueError):
        audit_shortcuts(cases)


def test_matched_signs_and_zeros() -> None:
    result = audit_directions([(2, -2), (2, 2), (-2, -2), (2, 0), (0, -2)])
    assert (result.pairs, result.positive_gains, result.both_directions) == (5, 3, 1)
    assert result.same_sign == 2
    assert result.common_component == 0
    assert result.directional_component == 4 / 5


def test_common_bias_fails_bidirectional_control() -> None:
    result = audit_directions([(1.0, 1.0)])
    assert result.directional_component == 0
    assert result.common_component == 1
    assert result.both_directions == 0
    with pytest.raises(ValueError):
        audit_directions([])
    with pytest.raises(ValueError):
        audit_directions([(1, -math.inf)])


def _panel(repeat: int = 1) -> list[Observation]:
    return [
        Observation(f"h{i}", f"q{item}", effect)
        for i, effect in enumerate([-1, -1, 1, 1])
        for item in range(4 * repeat)
    ]


def test_replicating_items_does_not_replicate_histories() -> None:
    base = audit_histories(_panel(), draws=1000)
    doubled = audit_histories(_panel(2), draws=1000)
    assert base.estimate == doubled.estimate == 0
    assert base.history_means == doubled.history_means
    assert base.history_interval == doubled.history_interval
    assert base.row_interval[1] > doubled.row_interval[1]
    assert base.row_interval[1] < base.history_interval[1]
    assert base.leave_one_out == (-1 / 3, 1 / 3)


def test_history_order_and_rng_are_reproducible() -> None:
    rows = _panel()
    expected = audit_histories(rows, seed=7, draws=100)
    assert expected == audit_histories(reversed(rows), seed=7, draws=100)
    assert expected.items_per_history == expected.histories == 4


def test_constant_panel() -> None:
    rows = [Observation("a", "x", 3.0), Observation("b", "x", 3.0)]
    result = audit_histories(rows, draws=100)
    assert result.row_interval == result.history_interval == (3, 3)
    assert result.estimate == 3


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [Observation("a", "x", 1)],
        [*_panel(), _panel()[0]],
        _panel()[:-1],
        [Observation("a", "x", 1), Observation("b", "y", 2)],
        [Observation(" ", "a", 1)],
        [Observation("a", " ", 2)],
        [Observation("a", "b", math.nan)],
    ],
)
def test_incomplete_history_panel(rows: list[Observation]) -> None:
    with pytest.raises(ValueError):
        audit_histories(rows)


def test_bootstrap_parameters() -> None:
    with pytest.raises(ValueError):
        audit_histories(_panel(), draws=1)
    with pytest.raises(ValueError):
        audit_histories(_panel(), seed=-1)
