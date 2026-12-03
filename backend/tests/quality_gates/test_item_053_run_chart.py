"""Quality gates for item [53] Run chart."""
import numpy as np
from statsmodels.sandbox.stats.runs import runstest_1samp

from app.spc.charts_variables import run_chart

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_53_1():
    r = run_chart(R)
    assert r.median == 13.5 and r.sides == [-1, 1, -1, 1, -1, 1, -1, 1, 1, -1]
    assert r.n_above == 5 and r.n_below == 5 and r.runs == 9
    assert abs(r.expected_runs - 6.0) <= 1e-4 and abs(r.z - 2.0125) <= 1e-4
    var = 2 * 5 * 5 * (2 * 5 * 5 - 10) / (100 * 9)
    assert abs(var - 2.2222) <= 1e-4
    assert abs(r.p_value - 0.0794) <= 1e-4 and r.p_method == "exact"
    from scipy import stats
    assert abs(2 * stats.norm.sf(2.0125) - 0.0442) <= 1e-4


def test_53_2():
    r = run_chart([1, 2, 3, 4, 5, 6])
    assert r.median == 3.5 and r.runs == 2 and r.expected_runs == 4.0


def test_53_3():
    rng = np.random.default_rng(533)
    for _ in range(100):
        x = rng.normal(size=30)
        z, _ = runstest_1samp(x, cutoff="median", correction=False)
        assert abs(run_chart(x).z - z) <= 1e-9


def test_53_4():
    r = run_chart([1, 2, 2, 2, 3, 4])
    assert r.n_on_median == 3 and r.n_above + r.n_below == 3


def test_53_5():
    r = run_chart([1, 1, 1, 9, 9, 1, 9, 9, 9, 9, 1, 1])
    sides = [s for s in r.sides if s != 0]
    best = cur = 1
    for a, b in zip(sides, sides[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    assert r.longest_run == best == 4
