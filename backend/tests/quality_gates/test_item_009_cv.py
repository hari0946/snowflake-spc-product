"""Quality gates for item [9] Coefficient of variation."""
import numpy as np

from app.spc.basic_stats import coefficient_of_variation as cv

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_9_1():
    r = cv(R)
    assert abs(r.cv - 0.1171) <= 1e-4 and abs(r.cv_pct - 11.71) <= 1e-2 and abs(r.cv - 1.5811 / 13.5) <= 1e-4


def test_9_2():
    assert abs(cv([v * 25.4 for v in R]).cv - cv(R).cv) <= 1e-12
    shifted = cv([v + 100 for v in R]).cv
    assert abs(shifted - 0.0139) <= 1e-4 and abs(shifted - cv(R).cv) > 0.1


def test_9_3():
    r = cv((-1, 0, 1))
    assert r.cv is None and r.reason_code == "MEAN_NEAR_ZERO"
    q = cv((0, 5, 6))
    assert q.cv is None and q.reason_code == "NON_POSITIVE_DATA"
    assert cv((3, 3, 3)).cv == 0.0


def test_9_4():
    assert cv((1e-13, 1.2e-13, 0.8e-13)).reason_code == "MEAN_NEAR_ZERO"
    assert cv((0.0098, 0.0100), resolution=0.01).reason_code == "MEAN_NEAR_ZERO"    # mean 0.0099 < 0.01
    ok = cv((0.0100, 0.0102), resolution=0.01)                                       # mean 0.0101
    assert ok.reason_code is None and ok.cv is not None


def test_9_5():
    r = cv(R)
    assert r.cv_pct == 100.0 * r.cv
