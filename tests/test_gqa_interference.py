import math
from dataclasses import replace

import pytest

from silent_traps import Intervention, audit_gqa
from silent_traps._intervals import student_interval
from silent_traps.gqa_interference import Discordance


def unit(c: str, i: str, effect: float, target: float = 1) -> Intervention:
    return Intervention(
        c, i, target, target, 0, 0, target + effect, target + effect, True, True
    )


def test_paired_directions_discordance_and_interactions() -> None:
    rows = [
        Intervention("a", "1", 2, 3, -2, 2, 1, 2, True, True),
        Intervention("a", "2", 2, 3, -2, 2, 1, 2, True, False),
        Intervention("b", "1", 1, 4, -1, 4, 3, 7, False, True),
        Intervention("b", "2", 1, 4, -1, 4, 3, 7, False, False),
    ]
    a = audit_gqa(rows, draws=100, seed=7, welch=True)
    assert a == audit_gqa(reversed(rows), draws=100, seed=7, welch=True)
    assert a.rows == 4 and a.cluster_sizes == {"a": 2, "b": 2}
    assert a.discordance == Discordance(1, 1, 1, 1)
    assert a.directional_asymmetry and a.asymmetric_clusters == ("a", "b")
    assert a.inject.estimate.interaction == 2
    assert a.restore.estimate.interaction == -2
    assert a.bidirectional.estimate.interaction == 0
    for d in (a.inject, a.restore, a.bidirectional):
        x = d.estimate
        assert x.marginal_target == x.joint - x.complement == x.target + x.interaction
    assert a.bidirectional.negative == a.bidirectional.positive == 1
    assert a.inject.positive == a.restore.negative == 2
    assert "opposition" in a.warnings[0]
    assert any("equivalence" in w for w in a.warnings)
    assert a.bidirectional.stratified_bootstrap == (0, 0)
    assert a.bidirectional.cluster_bootstrap == (-1, 1)
    assert a.bidirectional.welch_interval == (0, 0) and a.bidirectional.welch_df is None
    assert a.bidirectional.t_interval == pytest.approx((-12.70620474, 12.70620474))


def test_ratios_and_unequal_cluster_sizes() -> None:
    rows = [unit("a", "x", 1), unit("b", "x", 6, 3), unit("b", "y", 6, 3)]
    a = audit_gqa(rows, draws=100)
    b = a.bidirectional
    assert b.estimate.interaction == 3.5
    assert b.interaction_over_additive.mean_of_cluster_ratios == 1.5
    assert b.interaction_over_additive.ratio_of_overall_means == 7 / 4
    assert b.interaction_over_joint.mean_of_cluster_ratios == pytest.approx((0.5 + 2 / 3) / 2)
    assert b.marginal_over_target.ratio_of_overall_means == 11 / 4
    assert b.welch_interval is None and not a.warnings
    with pytest.raises(ValueError, match="two items"):
        audit_gqa(rows, draws=100, welch=True)


def test_zero_denominators_and_zero_variance() -> None:
    a = audit_gqa([unit("a", "x", 0, 0), unit("b", "x", 0)], draws=100).inject
    assert a.zero == 2 and a.t_interval == a.cluster_bootstrap == (0, 0)
    assert a.interaction_over_additive.mean_of_cluster_ratios is None
    assert a.interaction_over_additive.ratio_of_overall_means == 0
    b = audit_gqa([unit("a", "x", 1, -1), unit("b", "x", 1)], draws=100).restore
    assert b.t_interval == (1, 1)
    assert b.interaction_over_additive.mean_of_cluster_ratios == 0
    assert b.interaction_over_additive.ratio_of_overall_means is None


def test_welch_uses_within_stratum_paired_variances() -> None:
    rows = [unit("a", "1", -1), unit("a", "2", 1), unit("b", "1", -2), unit("b", "2", 2)]
    a = audit_gqa(rows, welch=True, draws=200).inject
    assert a.welch_df == pytest.approx(25 / 17)
    assert a.welch_interval == pytest.approx(student_interval(0, math.sqrt(5) / 2, 25 / 17))
    assert a.t_interval == (0, 0) and a.stratified_bootstrap == (-1.5, 1.5)


@pytest.mark.parametrize(
    ("df", "critical"), [(2, 4.30265273), (7, 2.36462425), (30, 2.04227246), (1000, 1.96233908)]
)
def test_student_limits(df: int, critical: float) -> None:
    assert student_interval(1, 2, df) == pytest.approx((1 - 2 * critical, 1 + 2 * critical))


def test_cancellation_preserves_small_terms() -> None:
    rows = [Intervention(c, "x", 1e16, 1e16, 1, 1, 1e16, 1e16, True, True) for c in ("a", "b")]
    assert audit_gqa(rows, draws=100).inject.estimate.interaction == -1


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, False])
def test_nonfinite(invalid: float) -> None:
    with pytest.raises(ValueError):
        replace(unit("a", "i", 1), joint_restore=invalid)


def test_invalid_panel() -> None:
    with pytest.raises(ValueError):
        unit("", "x", 1)
    with pytest.raises(ValueError):
        unit("c", " ", 1)
    with pytest.raises(ValueError):
        audit_gqa([unit("a", "x", 1)])
    with pytest.raises(ValueError):
        audit_gqa([unit("a", "x", 1)] * 2)
    with pytest.raises(ValueError):
        audit_gqa([], draws=True)


def test_opposite_item_signs_can_cancel_inside_every_cluster() -> None:
    rows = [
        Intervention(c, str(t), 0, 0, t, -t, 0, 0, False, False)
        for c in ("a", "b")
        for t in (1, -1)
    ]
    report = audit_gqa(rows, draws=100)
    assert report.asymmetric_items == 4 and not report.asymmetric_clusters
    assert not report.directional_asymmetry
    assert report.discordance.neither_pass == 4
    assert len(report.warnings) == 1 and "opposition" in report.warnings[0]


def test_outcomes_reject_truthy_strings() -> None:
    from typing import Any

    bad: Any = "false"
    with pytest.raises(ValueError, match="booleans"):
        replace(unit("a", "x", 1), target_pass=bad)
