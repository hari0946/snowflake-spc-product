"""Quality gates for item [122] Dixon's Q test."""
import numpy as np

from app.spc.distribution_checks import DIXON_CRIT_95, dixon_s_q_test as dq

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]


def test_122_1():
    r = dq(R2, ratio_type="r10")
    assert abs(r["q_high"] - 0.5) <= 1e-4 and r["q_critical"] == 0.493 and r["is_outlier"] is True
    rec = dq(R2)
    assert rec["ratio_type"] == "r11" and abs(rec["q_high"] - 0.5556) <= 1e-4 and abs((20 - 15) / (20 - 11) - 0.5556) <= 1e-4


def test_122_2():
    for rt, table in DIXON_CRIT_95.items():
        ns = sorted(table)
        assert all(table[a] > table[b] for a, b in zip(ns, ns[1:]))                 # critical values fall as n grows
    assert set(DIXON_CRIT_95["r10"]) >= {3, 4, 5, 6, 7} and set(DIXON_CRIT_95["r22"]) == set(range(14, 31))
    assert DIXON_CRIT_95["r10"][3] == 0.970 and DIXON_CRIT_95["r11"][8] == 0.554 and DIXON_CRIT_95["r21"][11] == 0.576


def test_122_3():
    rng = np.random.default_rng(1223)
    expect = {**{n: "r10" for n in range(3, 8)}, **{n: "r11" for n in range(8, 11)}, **{n: "r21" for n in range(11, 14)}, **{n: "r22" for n in range(14, 31)}}
    for n, rt in expect.items():
        assert dq(rng.normal(0, 1, n))["ratio_type"] == rt, n


def test_122_4():
    x = [1.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    r = dq(x)
    assert r["side"] == "low" and r["suspect_value"] == 1.0 and abs(r["q_low"] - (12 - 1) / (16 - 1)) <= 1e-12
    mirrored = dq([-v for v in x])
    assert mirrored["side"] == "high" and abs(mirrored["q_high"] - r["q_low"]) <= 1e-12


def test_122_5():
    crit = DIXON_CRIT_95["r10"][5]
    for q, flagged in ((crit - 1e-6, False), (crit + 1e-6, True)):
        x5 = 0.6 / (1 - q)                                   # Q = (x5 - 0.6) / (x5 - 0) = q
        r = dq([0.0, 0.2, 0.4, 0.6, x5], ratio_type="r10")
        assert abs(r["q_high"] - q) <= 1e-9 and r["is_outlier"] is flagged
