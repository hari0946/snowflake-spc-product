"""Quality gates for item [162] Sample size to detect a shift."""
import math

from scipy import stats

from app.spc.run_length import sample_size_to_detect_a_shift as ss, xbar_power


def test_162_1():
    r = ss(1.0, 0.5, 3.0)
    assert r["n_required"] == 9 and abs(xbar_power(1.0, 9, 3.0) - 0.5) <= 1e-4 and abs(r["achieved_power"] - 0.5) <= 1e-4
    h = ss(1.0, 0.9, 3.0)
    assert abs(stats.norm.ppf(0.9) - 1.2816) <= 1e-4 and abs(((3 + 1.2816) / 1.0) ** 2 - 18.33) <= 1e-2 and h["n_required"] == 19
    assert ss(3.0, 0.5, 3.0)["n_required"] == 1


def test_162_2():
    for d, p in ((1.0, 0.5), (1.0, 0.9), (0.7, 0.8), (1.5, 0.95)):
        n = ss(d, p, 3.0)["n_required"]
        assert xbar_power(d, n, 3.0) >= p - 1e-9 and (n == 1 or xbar_power(d, n - 1, 3.0) < p)


def test_162_3():
    by_d = [ss(d, 0.8)["n_required"] for d in (2.0, 1.5, 1.0, 0.7)]
    by_p = [ss(1.0, p)["n_required"] for p in (0.3, 0.5, 0.8, 0.95)]
    assert by_d == sorted(by_d) and by_p == sorted(by_p) and len(set(by_d)) > 1 and len(set(by_p)) > 1


def test_162_4():
    r = ss(1.0, 0.9, 3.0)
    assert r["n_required"] == math.ceil(((3 + stats.norm.ppf(0.9)) / 1.0) ** 2) == 19


def test_162_5():
    r = ss(0.3, 0.5, 3.0)
    assert r["n_required"] > 25 and "EWMA or CUSUM" in r["advice"]
    assert ss(1.0, 0.5, 3.0)["advice"] is None
