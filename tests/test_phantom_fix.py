from itertools import product

import pytest

from silent_traps import Transition, audit_phantom_fix
from silent_traps._intervals import clopper_pearson


def panel(*posts: str) -> list[Transition]:
    return [Transition(str(i), "swapped", post) for i, post in enumerate(posts)]


def test_counts_have_distinct_denominators() -> None:
    rows = panel(*(["swapped"] * 6 + ["both_right"] * 3 + ["degenerate_a"] * 66))
    rows.extend([Transition("x", "both_right", "swapped"), Transition("y", "ok", "ok")])
    a = audit_phantom_fix(rows, draws=500, seed=22)
    assert a == audit_phantom_fix(reversed(rows), draws=500, seed=22)
    assert a.rows == sum(sum(r.values()) for r in a.transitions.values()) == 77
    assert a.transitions["ok"]["swapped"] == 0
    assert a.transitions["swapped"]["degenerate_a"] == 66
    assert a.original.count == 75
    assert a.residual.rate == 6 / 75
    assert a.induced.rate == 1 / 2
    assert a.panel_post.count == a.residual.count + a.induced.count == 7
    assert a.panel_post.rate == 7 / 77
    assert a.target_error_reduction == 68 / 75
    assert a.genuine_recovery.rate == 3 / 75
    assert a.silent_collapse.rate == 66 / 75
    assert a.phantom_fix_flag


@pytest.mark.parametrize(
    ("residual", "new", "recovered", "flag"),
    [(5, 0, 1, True), (5, 1, 1, False), (4, 1, 1, True), (4, 0, 2, False)],
)
def test_flag_uses_net_panel_reduction_and_inclusive_bounds(
    residual: int, new: int, recovered: int, flag: bool
) -> None:
    rows = panel(
        *(
            ["swapped"] * residual
            + ["both_right"] * recovered
            + ["other_wrong"] * (10 - residual - recovered)
        )
    )
    if new:
        rows.append(Transition("extra", "other_wrong", "swapped"))
    result = audit_phantom_fix(rows, draws=100)
    assert result.other_substitutions == 10 - residual - recovered
    assert result.phantom_fix_flag is flag


def test_empty_strata_and_deterministic_bootstrap() -> None:
    a = audit_phantom_fix([Transition("x", "both_right", "swapped")], draws=100)
    assert a.original.count == 0 and a.panel_post.count == 1
    assert a.genuine_recovery.rate is None
    assert a.residual.clopper_pearson is None and a.residual.bootstrap is None
    assert a.target_error_reduction is None and a.reduction_bootstrap is None
    assert not a.phantom_fix_flag
    b = audit_phantom_fix(panel("both_right", "both_right"), draws=100)
    assert b.induced.rate is None
    assert b.reduction_bootstrap == b.genuine_recovery.bootstrap == (1, 1)
    assert b.silent_collapse.bootstrap == (0, 0)
    assert not b.phantom_fix_flag


def test_custom_target_cannot_also_be_a_collapse() -> None:
    states = ["degenerate_a", "degenerate_b", "both_right", "unknown"]
    rows = [
        Transition(str(i), pre, post) for i, (pre, post) in enumerate(product(states, repeat=2))
    ]
    a = audit_phantom_fix(rows, target_error=states[0], draws=100)
    assert all(v == 1 for r in a.transitions.values() for v in r.values())
    assert a.silent_collapse.count == a.residual.count == a.genuine_recovery.count == 1
    assert a.induced.count == 3 and a.target_error_reduction == 0


def test_exact_limits_including_sparse_and_central_cases() -> None:
    assert clopper_pearson(0, 10) == pytest.approx((0, 1 - 0.025**0.1))
    assert clopper_pearson(10, 10) == pytest.approx((0.025**0.1, 1))
    assert clopper_pearson(5, 10) == pytest.approx((0.187086028447, 0.812913971553))
    assert clopper_pearson(1, 1) == pytest.approx((0.025, 1))
    assert clopper_pearson(0, 10000)[1] == pytest.approx(1 - 0.025 ** (1 / 10000))


@pytest.mark.parametrize(
    "rows",
    [
        [],
        panel(""),
        panel("x") * 2,
        [Transition(" ", "ok", "ok")],
        [Transition("x", "ok ", "ok")],
    ],
)
def test_bad_panel(rows: list[Transition]) -> None:
    with pytest.raises(ValueError):
        audit_phantom_fix(rows)


def test_invalid_options() -> None:
    with pytest.raises(ValueError):
        audit_phantom_fix(panel("x"), target_error="both_right")
    with pytest.raises(ValueError):
        audit_phantom_fix(panel("x"), seed=-1)
    with pytest.raises(ValueError):
        audit_phantom_fix(panel("x"), draws=99)


def test_binomial_limits_invert_both_exact_tails() -> None:
    from math import comb, fsum

    for n in (2, 7, 25, 75):
        for k in range(n + 1):
            low, high = clopper_pearson(k, n)
            assert 0 <= low <= k / n <= high <= 1
            if k:
                tail = fsum(comb(n, j) * low**j * (1 - low) ** (n - j) for j in range(k, n + 1))
                assert tail == pytest.approx(0.025, abs=1e-12)
            if k < n:
                tail = fsum(comb(n, j) * high**j * (1 - high) ** (n - j) for j in range(k + 1))
                assert tail == pytest.approx(0.025, abs=1e-12)
