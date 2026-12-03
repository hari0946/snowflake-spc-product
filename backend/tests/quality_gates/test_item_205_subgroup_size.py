"""Quality gates for item [205] Logic: Subgroup size and sensitivity."""
import math

from scipy import stats

from app.spc.logic import subgroup_size_and_sensitivity as ss
from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import client, sb_frame


def _row(r, n):
    return next(x for x in r["table"] if x["n"] == n)


def test_205_1():
    r = ss(1.0, 0.5)
    for n, p, arl in ((1, 0.0228, 43.9), (5, 0.2225, 4.5), (9, 0.5000, 2.0)):
        assert abs(_row(r, n)["power"] - p) <= 1e-4 and abs(_row(r, n)["arl1"] - arl) <= 0.05
    assert r["n_required"] == 9 and ss(1.5, 0.5)["n_required"] == 4


def test_205_2():
    for d in (0.5, 1.0, 1.5, 2.0):
        for n in (1, 4, 9, 15):
            assert abs(_row(ss(d), n)["power"] - (1 - (stats.norm.cdf(3 - d * math.sqrt(n)) - stats.norm.cdf(-3 - d * math.sqrt(n))))) <= 1e-12
    assert ss(1.0, 0.9)["n_required"] == math.ceil(((3 + stats.norm.ppf(0.9)) / 1.0) ** 2) == 19


def test_205_3(monkeypatch):
    fake, c = client(monkeypatch, [1], limits=[], frame_override=sb_frame([[1, 2, 3, 4, 5]] * 3))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "STREAM_GUARDS": true}')
    body = {"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-02T00:00:00Z"}
    with c:
        r = c.post("/api/v1/charts", json=body)
    assert "NATURAL_SUBGROUPS_AVAILABLE" in r.json()["data"]["warnings"]


def test_205_4():
    r = ss(1.5, 0.5)
    assert _row(r, 4)["arl1"] < 3 and _row(r, 5)["arl1"] < 3
    assert "EWMA" in ss(0.5, 0.5)["recommendation"] and "EWMA" in ss(0.8, 0.5)["recommendation"]


def test_205_5():
    r = ss(1.0, 0.5, rate_per_h=60)
    assert _row(r, 5)["minutes_to_collect"] == 5.0 and abs(r["minutes_to_collect_required"] - 9.0) <= 1e-12
    assert ss(1.0, 0.5)["minutes_to_collect_required"] is None
