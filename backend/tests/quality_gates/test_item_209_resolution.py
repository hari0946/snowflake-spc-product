"""Quality gates for item [209] Logic: Measurement resolution."""
import numpy as np

from app.spc.logic import measurement_resolution as mr

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_209_1():
    a = mr([4, 4, 4, 4], [v for g in SG for v in g], 1.7197)
    assert a["n_distinct_ranges"] == 1 and a["status"] == "inadequate"
    ranges = [0, 1, 2] * 6 + [1, 2]                                              # twenty subgroups, ranges from {0, 1, 2}
    b = mr(ranges, [10, 11, 12, 13, 14], 0.6)
    assert b["n_distinct_ranges"] == 3 and abs(b["increment_over_sigma"] - 1.67) <= 1e-2 and b["status"] == "inadequate"
    good = [0.0] + [0.4, 0.8, 1.2, 1.6, 2.0] * 3 + [0.4, 0.8, 1.2, 1.6][:4]       # 6 distinct values, one zero in 20 (5 %)
    good = good + [2.0] * (20 - len(good))
    c = mr(good, [10.0, 10.1, 10.2, 10.3], 1.0)
    assert c["n_distinct_ranges"] == 6 and abs(c["share_zero_ranges"] - 0.05) <= 1e-12 and c["status"] == "adequate"


def test_209_2():
    fine = [0.0, 0.4, 0.8, 1.2]                                                      # increment 0.4 sigma
    r6 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    assert mr(r6, fine, 1.0)["status"] == "adequate" and mr(r6[:5], fine, 1.0)["status"] == "adequate"           # distinct ranges >= 5
    assert mr(r6[:4], fine, 1.0)["status"] == "marginal" and mr(r6[:3], fine, 1.0)["status"] == "inadequate"     # exactly 4: marginal
    assert mr([0.0] * 2 + r6[:5], fine, 1.0)["share_zero_ranges"] > 0.25 and mr([0.0] * 2 + r6[:5], fine, 1.0)["status"] == "inadequate"
    assert mr([0.0] + r6, fine, 1.0)["status"] == "adequate"                         # 1 zero of 7: within 25 %
    assert mr(r6, [0, 0.5], 1.0)["status"] == "adequate" and mr(r6, [0, 0.9], 1.0)["status"] == "marginal" and mr(r6, [0, 1.1], 1.0)["status"] == "inadequate"


def test_209_3():
    x = [round(0.1 * k, 1) for k in range(10)] + [0.1 + 0.2, 0.3]
    r = mr([0.1, 0.2, 0.3, 0.4, 0.5], [0.1 * k for k in range(10)] + [0.1 + 0.2], 1.0)
    assert r["increment_observed"] == 0.1


def test_209_4():
    x = np.array([10.0, 10.2, 10.1, 10.4, 10.3, 10.6, 10.5, 10.9, 10.7, 11.0])
    mrs = np.abs(np.diff(x))                                                       # individuals: the ranges are the moving ranges
    r = mr(mrs, x, 0.2)
    assert r["n_distinct_ranges"] >= 3 and r["increment_observed"] == 0.1


def test_209_5():
    assert mr([0.1, 0.2, 0.3, 0.4, 0.5], [10.0, 10.1, 10.2], 1.0, tolerance=1.0)["tolerance_rule_ok"] is True
    assert mr([0.1, 0.2, 0.3, 0.4, 0.5], [10.0, 10.2, 10.4], 1.0, tolerance=1.0)["tolerance_rule_ok"] is False
    assert mr([0.1, 0.2, 0.3, 0.4, 0.5], [10.0, 10.1], 1.0)["tolerance_rule_ok"] is None
