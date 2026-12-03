"""Quality gates for item [191] Runs about the median (Runs test)."""
import numpy as np
import pytest
from statsmodels.sandbox.stats.runs import runstest_1samp

from app.spc import rules
from app.spc.rules import runs_about_the_median_runs_test as rt

R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_191_1():
    r = rt(R10)
    assert r["n_above"] == 5 and r["n_below"] == 5 and r["runs"] == 9 and abs(r["expected_runs"] - 6.0) <= 1e-4 and abs(r["variance"] - 2.2222) <= 1e-4
    assert abs(r["z"] - 2.0125) <= 1e-4 and abs(r["p_normal"] - 0.0442) <= 1e-4 and abs(r["p_value"] - 0.0794) <= 1e-4 and abs(r["p_one_sided"] - 0.0397) <= 1e-4
    assert r["direction"] == "too_many"


def test_191_2():
    clustered = [1.0] * 12 + [9.0] * 12
    oscillating = [1.0, 9.0] * 12
    assert rt(clustered)["direction"] == "too_few" and rt(oscillating)["direction"] == "too_many"
    assert rt(clustered)["reject"] is True and rt(oscillating)["reject"] is True


def test_191_3():
    rng = np.random.default_rng(1913)
    for _ in range(50):
        x = rng.normal(0, 1, 30)
        assert abs(rt(x)["z"] - runstest_1samp(x, cutoff="median", correction=False)[0]) <= 1e-9


def test_191_4():
    r = rt([1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 4, 4], min_n=5)
    assert r["n_on_median"] >= 1 and r["n_above"] + r["n_below"] + r["n_on_median"] == 14


def test_191_5():
    rules.check_rules_for_chart(["RUNS_MEDIAN"], rules.RUN_CHART_TYPE)
    for chart in ("XBAR_R", "I_MR", "P_CHART"):
        with pytest.raises(rules.RuleNotAllowed):
            rules.check_rules_for_chart(["RUNS_MEDIAN"], chart)
