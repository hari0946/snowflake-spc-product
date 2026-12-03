"""Guardrails item 56: Modified limits (acceptance control chart). One test per guardrail: test_g56_<n>."""
import numpy as np
import pytest

from app.errors import InvalidInput, PreconditionFailed
from app.spc.charts_variables import modified_limits_acceptance_control_chart as ml


def test_g56_1():
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(InvalidInput):
            ml(19.0, 8.0, 1.5811, 5, delta=bad)
        with pytest.raises(InvalidInput):
            ml(19.0, 8.0, 1.5811, 5, alpha=bad)
    assert ml(19.0, 8.0, 1.5811, 5, delta=0.01, alpha=0.00135).feasible is True


def test_g56_2():
    for sigma in (6.0, 8.0):
        with pytest.raises(PreconditionFailed) as e:
            ml(19.0, 8.0, sigma, 5, delta=0.01)
        assert e.value.status_code == 409 and e.value.code == "NO_FEASIBLE_LIMITS" and e.value.extra["ucl"] <= e.value.extra["lcl"]
    ok = ml(19.0, 8.0, 4.0, 5, delta=0.01)
    assert ok.ucl > ok.lcl                                                              # crossed limits are never returned


def test_g56_3():
    for usl, lsl in ((8.0, 19.0), (10.0, 10.0)):
        with pytest.raises(InvalidInput):
            ml(usl, lsl, 1.0, 5)
    up = ml(19.0, None, 1.5811, 5, delta=0.01)
    assert up.ucl is not None and up.lcl is None and up.mu_upper is not None and up.mu_lower is None and up.cp is None
    lo = ml(None, 8.0, 1.5811, 5, delta=0.01)
    assert lo.lcl is not None and lo.ucl is None and lo.mu_lower is not None and lo.mu_upper is None


def _modified(monkeypatch, usl=19.0, lsl=8.0, values=None, limits=None):
    import pandas as pd
    from tests.fakes import FakeRepo, chart_row
    rng = np.random.default_rng(4)
    vals = values if values is not None else list(rng.normal(13.5, 0.4, 60))
    f = FakeRepo(monkeypatch, values=vals, chart=chart_row(CHART_TYPE="MODIFIED", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                                                          BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")), limits=limits)
    f.parameter_overrides = {"LSL": lsl, "USL": usl, "TARGET": 13.5}
    return f


def test_g56_4_and_5(monkeypatch):
    from app.spc.charts import CHART_TYPES
    assert "MODIFIED" in CHART_TYPES
    from fastapi.testclient import TestClient
    from app.main import app
    W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    _modified(monkeypatch)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
        assert r.status_code == 200, r.text
        lim = r.json()["data"]["limits"][0]
        z = 2.3263           # Z_delta (delta 0.01); the limits follow USL - (Z_delta - 3 / sqrt(5)) sigma
        assert lim["ucl"] > lim["lcl"] and abs(lim["ucl"] - (19.0 - (z - 3 / 5 ** 0.5) * lim["sigma"] * 5 ** 0.5)) < 0.05
    _modified(monkeypatch, usl=13.6, lsl=13.4)                  # a specification this tight: the limits would cross
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 409 and r.json()["code"] == "NO_FEASIBLE_LIMITS"
    _modified(monkeypatch, usl=None, lsl=None)
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED"


def test_g56_5_rules(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    _modified(monkeypatch)
    with TestClient(app) as c:
        r = c.put("/api/v1/charts/10/rules", json={"rule_set": "CUSTOM", "rules": [{"rule_code": "R4_RUN_8", "enabled": True}]}, headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


def test_g56_6():
    r = ml(19.0, 8.0, 1.5811, 5, delta=1e-20)                                           # 1 - delta rounds to 1.0: the quantile is infinite
    assert r.reason_code == "QUANTILE_UNDEFINED" and r.ucl is None and r.lcl is None and r.z_delta is None and r.feasible is False
    ok = ml(19.0, 8.0, 1.5811, 5, delta=0.01)
    assert ok.reason_code is None and np.isfinite(ok.z_delta) and np.isfinite(ok.z_alpha)


def test_g56_delta_alpha_are_request_parameters(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    _modified(monkeypatch)
    with TestClient(app) as c:
        for bad in ("0", "1", "-0.1", "1.5"):
            assert c.get("/api/v1/charts/10/series", params={**W, "delta": bad}).status_code == 400, bad
            assert c.get("/api/v1/charts/10/series", params={**W, "alpha": bad}).status_code == 400, bad
        a = c.get("/api/v1/charts/10/series", params=W).json()["data"]["limits"][0]
        b = c.get("/api/v1/charts/10/series", params={**W, "delta": 0.05}).json()["data"]["limits"][0]
    assert b["ucl"] > a["ucl"]                                   # a larger acceptable fraction nonconforming moves the upper limit up (the mean may sit closer to USL)
