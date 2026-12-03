"""Quality gates for item [204] Logic: Over-adjustment (tampering)."""
import numpy as np
import pandas as pd

from app.spc.logic import over_adjustment as oa

T0 = pd.Timestamp("2026-01-01 00:00")


def _times(n, minutes=60):
    return [T0 + pd.Timedelta(minutes=minutes * i) for i in range(n)]


def test_204_1():
    pts = _times(24)
    quiet = oa([pts[5], pts[12], pts[20]], [], pts, np.random.default_rng(1).normal(0, 1, 24))
    assert quiet["unwarranted"] == 3 and quiet["adjustments"] == 3 and quiet["unwarranted_rate"] == 1.0 and quiet["verdict"] == "possible_tampering"
    sig_t = pts[7]
    ok = oa([sig_t + pd.Timedelta(minutes=20)], [sig_t], pts, np.random.default_rng(2).normal(0, 1, 24))
    assert ok["unwarranted"] == 0 and ok["verdict"] == "ok"


def test_204_2():
    pts = _times(40)
    rng = np.random.default_rng(204)
    alt = oa([], [], pts, np.array([1.0, 2.0] * 20))
    assert alt["alternation_signals"] > 0 and alt["verdict"] == "possible_tampering"
    osc = np.r_[np.tile([0.0, 5.0], 10) + rng.normal(0, 0.01, 20), rng.normal(0, 0.01, 0)]
    runs = oa([], [], _times(20), osc)
    assert runs["runs_test"]["direction"] == "too_many" and runs["runs_test"]["p_value"] < 0.05 and runs["verdict"] == "possible_tampering"
    x = np.zeros(60); x[0] = 0.0
    neg = np.tile([1.0, -1.0], 30) + rng.normal(0, 0.3, 60)
    assert oa([], [], _times(60), neg)["r1"] < -1.96 / np.sqrt(60)
    lone = oa([pts[10]], [], pts, rng.normal(0, 1, 40))
    assert lone["unwarranted"] == 1 and lone["verdict"] == "possible_tampering"


def test_204_3():
    pts = _times(30)
    sig = pts[5]
    for adj_idx, want in ((14, 0), (15, 1)):                                    # look-back of 10 points: signal 9 points back is inside, 10 back is outside
        r = oa([pts[adj_idx]], [sig], pts, np.random.default_rng(3).normal(0, 1, 30), lookback_points=10)
        assert r["unwarranted"] == want, adj_idx
    assert oa([pts[20]], [sig], pts, np.random.default_rng(3).normal(0, 1, 30), lookback_points=20)["unwarranted"] == 0


def test_204_4(monkeypatch):
    import asyncio
    from tests.fakes import FakeRepo
    from tests.test_logic_routes import client
    fake, c = client(monkeypatch, [12, 15, 11, 14, 13, 16, 12, 14, 15, 13])
    fake.events = [[1, "M1", "ENGINEERED_ADJUSTMENT", "2026-01-01 00:05:00", None, None], [2, "M1", "ENGINEERED_ADJUSTMENT", "2026-01-01 00:07:00", None, None]]
    with c:
        d = c.get("/api/v1/charts/10/adjustment-audit", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    assert d["adjustments"] == 0 and d["engineered_adjustments_excluded"] == 2


def test_204_5():
    r10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
    r = oa([], [], _times(10), r10)
    assert r["verdict"] is None and r["runs_test"] is None
