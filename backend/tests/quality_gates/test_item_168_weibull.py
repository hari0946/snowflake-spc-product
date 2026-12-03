"""Quality gates for item [168] Weibull reliability."""
import math

import numpy as np
from scipy import stats

from app.spc.supporting import weibull_evaluate as we, weibull_reliability as wr


def test_168_1():
    r = we(2, 100, 50)
    assert abs(r["reliability"] - 0.7788) <= 1e-4 and abs(r["hazard"] - 0.0100) <= 1e-4 and abs(r["mttf"] - 88.62) <= 1e-2
    assert abs(r["b10"] - 32.46) <= 1e-2 and abs(r["b50"] - 83.26) <= 1e-2
    e = we(1, 100, 37.0)
    assert abs(e["hazard"] - 1 / 100) <= 1e-15 and abs(we(1, 100, 900.0)["hazard"] - 1 / 100) <= 1e-15


def test_168_2():
    d = stats.weibull_min(c=2, scale=100)
    r = we(2, 100, 50)
    assert abs(r["reliability"] - d.sf(50)) <= 1e-12 and abs(r["hazard"] - d.pdf(50) / d.sf(50)) <= 1e-12
    assert abs(r["mttf"] - d.mean()) <= 1e-9 and abs(r["b10"] - d.ppf(0.1)) <= 1e-9 and abs(r["b50"] - d.ppf(0.5)) <= 1e-9


def test_168_3():
    rng = np.random.default_rng(1683)
    t = 100 * rng.weibull(2.0, 200)
    r = wr(t)
    assert abs(r["beta"] - 2) / 2 < 0.10 and abs(r["eta"] - 100) / 100 < 0.10
    c = 110.0                                                         # right-censoring time chosen to censor about 30 % of the units
    t2 = 100 * rng.weibull(2.0, 400)
    fail, susp = t2[t2 <= c], np.full((t2 > c).sum(), c)
    assert 0.2 < len(susp) / 400 < 0.45
    mle = wr(fail, susp)
    naive = wr(fail)                                                  # ignoring the censored units: biased low
    assert abs(mle["beta"] - 2) / 2 < 0.15 and abs(mle["eta"] - 100) / 100 < 0.15
    assert abs(naive["eta"] - 100) > abs(mle["eta"] - 100) + 10


def test_168_4():
    for beta, eta in ((2, 100), (0.7, 50), (3.5, 400)):
        r = we(beta, eta, 1.0)
        d = stats.weibull_min(c=beta, scale=eta)
        assert abs(d.sf(r["b10"]) - 0.9) <= 1e-12 and abs(d.sf(r["b50"]) - 0.5) <= 1e-12


def test_168_5():
    assert abs(we(0.5, 100, 10)["mttf"] - 200) <= 1e-9 and abs(math.gamma(1 + 1 / 0.5) - 2) <= 1e-12
