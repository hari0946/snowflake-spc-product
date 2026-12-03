"""Quality gates for item [197] Logic: Phase I and Phase II."""
import numpy as np
import pytest

from app.spc.charts import imr_limits
from app.spc.logic import limit_state, phase_i_and_phase_ii as p12
from app.spc.subgroups import trial_limits_phase_i
from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import MGR, QE, client, guarded


def test_197_1(monkeypatch):
    r = p12(list(SAMPLE_A) + [30], [False] * 10 + [True])
    p1, p2 = r["passes"]
    assert abs(p1["ucl"] - 25.6347) <= 1e-3 and abs(p1["sigma"] - 4 / 1.128379) <= 1e-3 and p1["flagged"] == [10]
    assert abs(p2["cl"] - 13.5) <= 1e-9 and abs(p2["ucl"] - 20.2944) <= 1e-3 and abs(p2["lcl"] - 6.7056) <= 1e-3 and p2["n"] == 10
    fake, c = guarded(monkeypatch, SAMPLE_A)                                  # N_POINTS 10, below the minimum of 20
    with c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=QE).status_code == 409
        forced = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "reason": "short-run part, 10 pieces"}, headers=MGR)
    assert forced.status_code == 201 and fake.inserted_limits[0]["n_points"] == 10


def test_197_2(monkeypatch):
    assert limit_state(None) == "trial" and limit_state({"LOCKED_BY": None}) == "trial"
    assert limit_state({"LOCKED_BY": "a", "VALID_TO": None}) == "frozen" and limit_state({"LOCKED_BY": "a", "VALID_TO": "2026-02-01"}) == "superseded"
    fake, c = client(monkeypatch, SAMPLE_A)                                   # a frozen chart cannot be frozen again (no way back to trial)
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_ALREADY_FROZEN"


def test_197_3():
    x = list(SAMPLE_A) + [30]
    assert len(p12(x, [False] * 10 + [True], max_passes=3)["passes"]) <= 3
    with pytest.raises(ValueError):
        p12(x, [False] * 10 + [True], max_passes=4)
    with pytest.raises(ValueError):
        trial_limits_phase_i(range(11), x, [False] * 10 + [True], imr_limits, max_passes=4)
    rng = np.random.default_rng(1973)
    wild = np.r_[rng.normal(0, 1, 30), [15, 40, 90, 200]]
    assert trial_limits_phase_i(range(34), wild, [True] * 34, imr_limits).pass_no <= 3


def test_197_4():
    x = list(SAMPLE_A) * 3 + [40, 41, 42, 43]                                   # 4 of 34 excluded, more than 10 %
    r = trial_limits_phase_i(range(len(x)), x, [False] * 30 + [True] * 4, imr_limits)
    assert r.n_excluded / len(x) > 0.10 and r.baseline_status == "rejected"


def test_197_5(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22])
    with c:
        before = c.get("/api/v1/charts/10/limits").json()["data"] if c.get("/api/v1/charts/10/limits").status_code == 200 else None
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
        after = c.get("/api/v1/charts/10/limits").json()["data"] if c.get("/api/v1/charts/10/limits").status_code == 200 else None
    sig = [p for p in d["points"] if p["signals"]]
    assert len(sig) == 1 and sig[0]["value"] == 22 and fake.inserted_limits == [] and before == after
