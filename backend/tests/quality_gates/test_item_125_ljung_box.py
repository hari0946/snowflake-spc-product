"""Quality gates for item [125] Ljung-Box test."""
import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox

from app.spc.distribution_checks import ljung_box_test as lb

TR = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]


def test_125_1():
    r = lb(TR, h=3, min_n=10)
    rs = np.array(r["r"])
    assert np.allclose(rs, [0.6940, 0.4146, 0.1608], atol=1e-4)
    assert abs(sum(v ** 2 / (10 - k) for k, v in enumerate(rs, start=1)) - 0.07869) <= 1e-3
    assert abs(r["q"] - 9.4430) <= 1e-3 and r["df"] == 3 and abs(r["p_value"] - 0.0239) <= 1e-3 and r["reject"] is True


def test_125_2():
    ref = acorr_ljungbox(np.array(TR), lags=[3])
    r = lb(TR, h=3, min_n=10)
    assert abs(r["q"] - float(ref["lb_stat"].iloc[0])) <= 1e-9 and abs(r["p_value"] - float(ref["lb_pvalue"].iloc[0])) <= 1e-9


def test_125_3():
    assert lb(TR, h=3, min_n=10)["df"] == 3
    assert lb(np.random.default_rng(1253).normal(0, 1, 60), h=8, fitted_params=3, min_n=30)["df"] == 5            # h - p - q


def test_125_4():
    rng = np.random.default_rng(1254)
    rej = np.mean([lb(rng.normal(0, 1, 100), h=10)["reject"] for _ in range(1000)])
    assert 0.03 <= rej <= 0.07


def test_125_5():
    rng = np.random.default_rng(1255)
    e = rng.normal(0, 1, 200)
    qs = []
    for phi in (0.0, 0.3, 0.6, 0.9):
        x = np.zeros(200)
        for i in range(1, 200):
            x[i] = phi * x[i - 1] + e[i]
        qs.append(lb(x, h=10)["q"])
    assert qs == sorted(qs) and qs[-1] > qs[0]
