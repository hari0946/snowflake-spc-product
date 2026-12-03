"""Guardrails item 25: Grand mean and average spread. One test per guardrail: test_g25_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc import subgroups as sg
from tests.fakes import FakeRepo
import pandas as pd

from tests.fakes import chart_row
from tests.test_xbar_r import H

CL = "/api/v1/charts/10/centre-lines"


def chart(size=5, **kw):
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=size, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


def _centre(monkeypatch, values, chart_kw=None, excluded=()):
    fake = FakeRepo(monkeypatch, values=values, chart=chart(**(chart_kw or {})))
    fake.excluded_ids = list(excluded)
    with TestClient(app) as c:
        return c.get(CL), fake


def test_g25_1(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        sg.grand_mean_and_average_spread([[1.0, 2.0, 3.0]])
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    r, _ = _centre(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0])                             # one subgroup of five
    assert r.status_code == 422 and r.json()["n_required"] == 2
    d = sg.grand_mean_and_average_spread([[1.0, 2.0], [3.0, 5.0]])
    assert d.is_trial is True                                                          # fewer than 20 subgroups: recommended minimum is 20
    assert sg.grand_mean_and_average_spread([[1.0, 2.0]] * 20).is_trial is False


def test_g25_2(monkeypatch):
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5                              # every subgroup range is 0
    r, _ = _centre(monkeypatch, flat)
    assert r.status_code == 200 and r.json()["data"]["rbar"] == 0.0
    with TestClient(app) as c:
        FakeRepo(monkeypatch, values=flat, chart=chart())
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert f.status_code == 422 and f.json()["code"] == "ZERO_VARIANCE", f.text            # the chart refuses to build limits
    assert "gauge resolution" in f.json()["detail"].lower()                                # the hint


def test_g25_3(monkeypatch):
    d = sg.grand_mean_and_average_spread([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0], [1.0, 5.0, 3.0, 2.0]])
    assert d.equal_n is False and d.rbar is None and d.rbar_reason_code == "UNEQUAL_N"
    assert d.xbarbar == pytest.approx(np.mean(np.concatenate([[1, 2, 3, 4], [2, 4, 6], [1, 5, 3, 2]])), abs=1e-12)
    eq = sg.grand_mean_and_average_spread([[1.0, 2.0], [3.0, 5.0]])
    assert eq.rbar == 1.5 and eq.rbar_reason_code is None
    r, _ = _centre(monkeypatch, [float(i) for i in range(14)], {"size": 5})   # sizes 5, 5, 4
    assert r.json()["data"]["rbar"] is None and r.json()["data"]["rbar_reason_code"] == "UNEQUAL_N"


def test_g25_4(monkeypatch):
    vals = [float(i % 5) + 10 * (i // 5) for i in range(30)]                           # six subgroups of five
    r, _ = _centre(monkeypatch, vals)
    assert r.json()["data"]["k"] == 6
    r, _ = _centre(monkeypatch, vals, excluded=[1000 + i for i in range(5)])           # the whole first subgroup is excluded
    assert r.json()["data"]["k"] == 5                                                  # excluded subgroups do not count in k
    FakeRepo(monkeypatch, values=vals, chart=chart())
    with TestClient(app) as c:
        for body in ({"is_excluded": True}, {"is_excluded": True, "reason": ""}, {"is_excluded": True, "reason": "short"}):
            resp = c.patch("/api/v1/measurements/1000/exclusion", json=body, headers=H)
            assert resp.status_code == 400, (body, resp.status_code, resp.text)


def test_g25_5(monkeypatch):
    vals = [1.0, 2.0, float("nan"), 4.0, 5.0] + [6.0, 7.0, 8.0, float("inf"), 10.0] + [3.0, 4.0, 5.0, 6.0, 7.0]
    r, _ = _centre(monkeypatch, vals, {"size": 4})
    assert r.status_code == 200 and np.isfinite(r.json()["data"]["xbarbar"]) and r.json()["meta"]["n_null"] == 2


def test_g25_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.5 + (i // 5) * 0.1 for i in range(100)], chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201, r.text
    assert len(fake.inserted_limits) == 1
    entries = [a for a in fake.audit_log if a["entity_type"] == "CHART" or "LIMIT" in str(a["action"]).upper()]
    assert entries and entries[-1]["actor"] == "alice" and entries[-1]["role"] == "quality_engineer"
    import inspect
    from app.db import repo
    src = inspect.getsource(repo._insert_limits) if hasattr(repo, "_insert_limits") else inspect.getsource(repo.insert_limits)
    assert "%(" in src or "%s" in src and "f\"" not in src                                # bound parameters, no string-built SQL
