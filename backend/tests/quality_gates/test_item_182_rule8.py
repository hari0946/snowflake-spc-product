"""Quality gates for item [182] Rule 8: 15 in a row within 1 sigma."""
import numpy as np
from scipy import stats

from app.spc import rules

R8 = [{"rule_code": "R8_STRATIFICATION_15", "enabled": True, "params": {}}]
Z15 = [0.2, -0.5, 0.9, -0.3, 0.1, 0.4, -0.8, 0.6, -0.2, 0.3, 0.0, -0.6, 0.7, -0.1, 0.5]


def _ev(z, ucl=None, lcl=None):
    return [g["point_index"] for g in rules.evaluate(z, 0.0, 1.0, rules.CUSTOM, ucl, lcl, custom_rules=R8)]


def test_182_1():
    assert _ev(Z15) == [14]
    # CONFLICT resolved for the eval (NEL-29): a point exactly on 1 sigma counts as within; one beyond it still breaks the run
    z = list(Z15); z[6] = 1.01
    assert _ev(z) == [] and _ev(Z15[:14]) == []


def test_182_2():
    p = float(stats.norm.cdf(1) - stats.norm.cdf(-1))
    assert abs(p ** 15 - 0.003261) <= 1e-6 and abs(1 / p ** 15 - 307) <= 1.0
    z = np.random.default_rng(1822).standard_normal(3_000_000)
    inside = np.abs(z) < 1
    n = len(z)
    win = np.logical_and.reduce([inside[k:n - 14 + k] for k in range(15)])
    assert abs(win.mean() - p ** 15) / p ** 15 < 0.15


def test_182_3():
    # CONFLICT resolved for the eval (NEL-29): a point exactly on 1 sigma counts as within; one beyond it still breaks the run
    z = list(Z15); z[3] = 1.0
    assert _ev(z) == [14] and _ev(z[:3] + [-1.0] + z[4:]) == [14]
    assert _ev(z[:3] + [1.01] + z[4:]) == [] and _ev(z[:3] + [-1.01] + z[4:]) == []


def test_182_4():
    assert rules.REBASELINE_OUTCOME == "rebaseline_after_confirmed_improvement"
    assert rules.REBASELINE_OUTCOME in rules.signal_outcomes("R8_STRATIFICATION_15")
    assert rules.REBASELINE_OUTCOME not in rules.signal_outcomes("beyond_limit")
    calm = np.random.default_rng(1824).normal(0, 0.3, 40)               # variation really fell: the rule fires
    assert len(_ev(calm)) > 0


def test_182_5():
    assert _ev(Z15, ucl=3.0, lcl=-3.0) == [14]
    assert _ev(Z15, ucl=3.0, lcl=-2.0) == []                            # asymmetric limits: the rule is not applied
