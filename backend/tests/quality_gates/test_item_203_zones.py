"""Quality gates for item [203] Logic: Zones."""
import numpy as np

from app.spc import rules
from app.spc.logic import zones


def test_203_1():
    z = zones(13.5, 15.8073, 11.1927, [13, 14, 12, 15])
    assert abs((15.8073 - 13.5) / 3 - 0.7691) <= 1e-4
    assert abs(z["zones"]["u1"] - 14.2691) <= 1e-4 and abs(z["zones"]["u2"] - 15.0382) <= 1e-4 and abs(z["zones"]["l1"] - 12.7309) <= 1e-4 and abs(z["zones"]["l2"] - 11.9618) <= 1e-4
    assert [(p["zone"], p["side"]) for p in z["points"]] == [("C", "below"), ("C", "above"), ("B", "below"), ("B", "above")]
    r = zones(4.0, 8.458, 0.0, lcl_is_clamped=True)
    assert r["zones"]["l1"] is None and r["zones"]["l2"] is None and r["zones"]["u1"] is not None


def test_203_2():
    z = zones(0.0, 3.0, -3.0, [1.0, 2.0, 3.0, -1.0, -2.0, -3.0, 0.99])
    assert [p["zone"] for p in z["points"]] == ["B", "A", "OUT", "B", "A", "OUT", "C"]                  # on a boundary: the outer zone
    assert rules.evaluate([3.0], 0.0, 1.0, rules.CUSTOM, custom_rules=[{"rule_code": "beyond_limit", "enabled": True, "params": {}}]) == []      # the rule stays strict
    assert len(rules.evaluate([1.0], 0.0, 1.0, rules.CUSTOM, custom_rules=[{"rule_code": "R3_4OF5_1S", "enabled": True, "params": {}}])) == 0


def test_203_3():
    z = zones(10.0, 13.0, 6.0, [11.5, 8.5, 9.5, 12.5])                                                  # upper band 1.0, lower band 4/3
    assert abs(z["zones"]["u1"] - 11.0) <= 1e-12 and abs(z["zones"]["l1"] - (10 - 4 / 3)) <= 1e-12 and abs(z["zones"]["l2"] - (10 - 8 / 3)) <= 1e-12
    assert z["points"][1]["zone"] == "B" and z["points"][2]["zone"] == "C"


def test_203_4():
    n = np.array([4, 9, 16])
    xbar, mu, sigma = np.array([14.0, 14.0, 14.0]), 13.5, 2.0
    std = (xbar - mu) / (sigma / np.sqrt(n))                                                           # standardised scale, limits +-3
    z = zones(0.0, 3.0, -3.0, list(std))
    assert [p["zone"] for p in z["points"]] == ["C", "C", "B"]                                         # 0.5, 0.75, 1.0 (on the boundary, outer zone)


def test_203_5():
    a, b = zones(13.5, 13.5 + 3 * 0.7691, 13.5 - 3 * 0.7691), zones(13.5, 13.5 + 3 * 1.5382, 13.5 - 3 * 1.5382)
    assert abs((b["zones"]["u1"] - 13.5) - 2 * (a["zones"]["u1"] - 13.5)) <= 1e-9 and abs((13.5 - b["zones"]["l2"]) - 2 * (13.5 - a["zones"]["l2"])) <= 1e-9
