import math
from itertools import product

import pytest

from silent_traps import Margins, audit_interaction, compare_readouts, round_bfloat16


def test_argmax_ambiguity_includes_both_tie_policies() -> None:
    rows = [
        ([2, 2, 0], [0, 1, 0]),  # winner can be preserved
        ([0, 1, 1], [1, 0, 0]),  # winner cannot be preserved
        ([1, 1, 0], [1, 1, 0]),  # two independent decisions
        ([1, 0, 0], [2, 0, 0]),  # unique and shared
    ]
    result = compare_readouts(rows)
    assert result.rows == 4
    assert (result.native_ties, result.reference_ties) == (3, 1)
    assert (result.winner_changes, result.changes_on_native_ties) == (2, 2)
    assert (result.minimum_changes, result.maximum_changes) == (1, 3)


def test_ambiguity_bounds_exhaustive_for_three_tokens() -> None:
    vectors = list(product([0.0, 1.0], repeat=3))
    for x, y in product(vectors, repeat=2):
        result = compare_readouts([(x, y)])
        possible = {
            int(i != j)
            for i, j in product(range(3), repeat=2)
            if x[i] == max(x) and y[j] == max(y)
        }
        assert (result.minimum_changes, result.maximum_changes) == (
            min(possible),
            max(possible),
        )
        assert result.winner_changes == int(x.index(max(x)) != y.index(max(y)))


def test_top_ties_are_exact_and_only_at_maximum() -> None:
    result = compare_readouts([([2, 1, 1], [2, math.nextafter(2.0, math.inf), 1])])
    assert result.native_ties == result.reference_ties == 0
    assert result.minimum_changes == result.winner_changes == 1
    assert result.changes_on_native_ties == 0


@pytest.mark.parametrize(
    ("x", "y"),
    [([1.0], [1.0]), ([], []), ([0, 1], [0, 1, 2]), ([1, 1], [math.nan, 2])],
)
def test_malformed_pairs(x: list[float], y: list[float]) -> None:
    with pytest.raises(ValueError):
        compare_readouts([(x, y)])


def test_empty_scores() -> None:
    with pytest.raises(ValueError):
        compare_readouts([])
    with pytest.raises(ValueError):
        audit_interaction([])


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True])
def test_nonfinite_inputs(bad: float) -> None:
    with pytest.raises(ValueError):
        Margins(1, 2, 3, bad)
    with pytest.raises(ValueError):
        compare_readouts([([1, bad], [0, 1])])


def test_additive_threshold_crossing() -> None:
    result = audit_interaction([Margins(-3, -1, -1, 1)])
    assert result.margin_interaction == result.mean_absolute_interaction == 0
    assert result.decision_interaction == result.additive_decision_interaction == 1
    assert result.additive_mismatches == 0


def test_interaction_changes_sign_across_scales() -> None:
    result = audit_interaction([Margins(-1, 1, 1, 8)])
    assert result.margin_interaction == 5
    assert result.decision_interaction == -1
    assert result.additive_mismatches == 0


def test_opposing_errors_cancel_in_mean_but_not_on_items() -> None:
    rows = [Margins(-3, -1, -1, -1), Margins(3, 1, 1, 1)]
    result = audit_interaction(iter(rows))
    assert result.margin_interaction == result.decision_interaction == 0
    assert result.mean_absolute_interaction == 2
    assert result.additive_mismatches == 2
    assert result.rows_with_ties == 0


def test_all_threshold_tie_bounds_by_enumeration() -> None:
    for values in product([-1, 0, 1], repeat=4):
        options = [[0, 1] if v == 0 else [int(v > 0)] for v in values]
        possible = {d - c - b + a for a, b, c, d in product(*options)}
        result = audit_interaction([Margins(*values)])
        assert result.decision_bounds == (min(possible), max(possible))
        assert result.decision_interaction in possible
        assert result.rows_with_ties == (0 in values)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.0 + 2.0**-8, 1.0),
        (1.0 + 3.0 * 2.0**-8, 1.0 + 2.0**-6),
        (-1.0 - 3.0 * 2.0**-8, -1.0 - 2.0**-6),
        (2.0**-133, 2.0**-133),
        (2.0**-134, 0.0),
        (22.068954467773438, 22.125),
        (22.1788387298584, 22.125),
    ],
)
def test_rounding_to_nearest_even(value: float, expected: float) -> None:
    assert round_bfloat16(value) == expected
    assert round_bfloat16(expected) == expected


def test_signed_zero_and_overflow() -> None:
    assert math.copysign(1, round_bfloat16(-0.0)) == -1
    with pytest.raises(ValueError):
        round_bfloat16(1e100)
    with pytest.raises(ValueError):
        round_bfloat16(3.401e38)
