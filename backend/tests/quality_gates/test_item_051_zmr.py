"""Quality gates for item [51] Short-run chart (Z-MR)."""
import numpy as np

from app.spc import constants
from app.spc.charts_variables import product_estimates, short_run_chart_z_mr as zmr

HIST = {"A": (50.0, 2.0), "B": (80.0, 4.0)}


def _est(values=(), products=()):
    return product_estimates(list(values), list(products), HIST)


def test_51_1():
    r = zmr([53.0, 76.0], ["A", "B"], _est())
    assert r.z[0] == 1.5 and r.z[1] == -1.0 and r.mr_z[1] == 2.5


def test_51_2():
    assert abs(3.266532 * 1.128379 - 3.686) <= 1e-3 and abs(constants.D4(2) * constants.d2(2) - 3.686) <= 1e-3
    assert abs(constants.d2(2) - 1.128) <= 1e-3


def test_51_3():
    prods = ["A", "B", "A", "B", "A"]
    vals = [52.0, 84.0, 48.0, 78.0, 54.0]
    r = zmr(vals, prods, _est())
    assert r.z == [1.0, 1.0, -1.0, -0.5, 2.0]
    assert r.mr_z[1:] == [abs(b - a) for a, b in zip(r.z, r.z[1:])]             # MR across products, in time order


def test_51_4():
    rng = np.random.default_rng(514)
    vals = list(rng.normal(50, 2, 10)) + list(rng.normal(80, 4, 10))
    prods = ["A"] * 10 + ["B"] * 10
    by_product = product_estimates(vals, prods)
    hist = product_estimates(vals, prods, HIST)
    za = zmr(vals, prods, by_product).z
    zb = zmr(vals, prods, hist).z
    assert za != zb
    assert by_product["A"].sigma_source == "by_product" and hist["A"].sigma_source == "historical"


def test_51_5():
    rng = np.random.default_rng(515)
    vals = list(rng.normal(50, 2, 3000)) + list(rng.normal(80, 4, 3000))
    prods = ["A"] * 3000 + ["B"] * 3000
    z = np.array(zmr(vals, prods, product_estimates(vals, prods)).z, float)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05
