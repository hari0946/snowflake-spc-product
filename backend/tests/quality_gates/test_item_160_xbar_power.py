"""Quality gates for item [160] Chance an X-bar chart detects a shift."""
import numpy as np
from scipy import stats

from app.spc.run_length import chance_an_x_bar_chart_detects_a_shift as det, xbar_power


def test_160_1():
    r = det(5, 1.0, 3.0)
    assert abs(np.sqrt(5) - 2.2361) <= 1e-4 and abs(stats.norm.cdf(3 - np.sqrt(5)) - 0.777546) <= 1e-6
    assert abs(r["power"] - 0.2225) <= 1e-4 and abs(r["arl1"] - 4.495) <= 1e-3
    h = det(4, 1.5, 3.0)
    assert abs(h["power"] - 0.5000) <= 1e-4 and abs(h["arl1"] - 2.00) <= 1e-2
    assert abs(det(5, 0.0, 3.0)["power"] - 0.0027) <= 1e-4


def test_160_2():
    for n, d in ((1, 1.0), (4, 0.7), (9, 0.3), (25, 0.5)):
        ref = 1 - (stats.norm.cdf(3 - d * np.sqrt(n)) - stats.norm.cdf(-3 - d * np.sqrt(n)))
        assert abs(det(n, d, 3.0)["power"] - ref) <= 1e-12


def test_160_3():
    for d in (0.2, 0.9, 2.3):
        assert abs(det(5, d)["power"] - det(5, -d)["power"]) <= 1e-15


def test_160_4():
    ps = [det(n, 0.8)["power"] for n in (1, 2, 4, 9, 16)]
    qs = [det(4, d)["power"] for d in (0.0, 0.3, 0.6, 1.0, 2.0)]
    assert ps == sorted(ps) and qs == sorted(qs) and len(set(ps)) == 5


def test_160_5():
    r = det(5, 1.0, 3.0, curve_max=2.0, curve_points=9)
    assert len(r["curve"]) == 9
    for pt in r["curve"]:
        d = pt["delta"]
        manual = stats.norm.cdf(3 - d * np.sqrt(5)) - stats.norm.cdf(-3 - d * np.sqrt(5))       # beta
        assert abs((1 - pt["power"]) - manual) <= 1e-12
