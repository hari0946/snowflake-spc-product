"""Quality gates for item [164] OC curve."""
import numpy as np
from scipy import stats

from app.spc.supporting import acceptance_probability as pa, oc_curve


def test_164_1():
    b = stats.binom(50, 0.02)
    assert abs(b.pmf(0) - 0.36417) <= 1e-4 and abs(b.pmf(1) - 0.37160) <= 1e-4 and abs(b.pmf(2) - 0.18580) <= 1e-4
    assert abs(pa(50, 2, 0.02) - 0.9216) <= 1e-4
    assert abs(pa(50, 2, 0.02, lot_size=1000, hypergeometric=True) - 0.9264) <= 1e-4 and abs(pa(50, 2, 0.0) - 1.0) <= 1e-12


def test_164_2():
    assert abs(pa(50, 2, 0.02) - stats.binom.cdf(2, 50, 0.02)) <= 1e-12
    assert abs(pa(50, 2, 0.02, lot_size=1000, hypergeometric=True) - stats.hypergeom.cdf(2, 1000, 20, 50)) <= 1e-12


def test_164_3():
    ps = np.linspace(0, 1, 201)
    v = [pa(50, 2, p) for p in ps]
    assert all(a >= b - 1e-15 for a, b in zip(v, v[1:])) and v[0] == 1.0 and v[-1] == 0.0


def test_164_4():
    big = oc_curve(50, 2, lot_size=400)
    assert big["model"] == "hypergeometric" and 50 / 400 > 0.1
    assert oc_curve(50, 2, lot_size=1000)["model"] == "binomial" and oc_curve(50, 2)["model"] == "binomial"


def test_164_5():
    c = oc_curve(50, 2, p_max=0.2, points=101)["curve"]
    assert len(c) >= 50 and c[0]["p"] == 0.0 and abs(c[-1]["p"] - 0.2) <= 1e-12
