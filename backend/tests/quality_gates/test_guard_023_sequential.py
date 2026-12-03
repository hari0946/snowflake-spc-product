"""Guardrails item 23: Sequential subgroups. One test per guardrail: test_g23_<n>."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InvalidInput
from app.main import app
from app.spc import prepare as prep
from app.spc import subgroups as sg
from tests.fakes import FakeRepo, measurements_frame

URL = "/api/v1/parameters/1/subgroups"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, n, events=(), params=None):
    fake = FakeRepo(monkeypatch, values=values)
    fake.events = list(events)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "n": n, **(params or {})})


def test_g23_1(monkeypatch):
    for n in ("1", "0", "-3", "2.5", "abc"):
        r = _get(monkeypatch, list(range(20)), n)
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
    assert "I-MR" in _get(monkeypatch, [1.0] * 5, "1").json()["detail"]
    d = _get(monkeypatch, [float(i) for i in range(60)], 30).json()["data"]               # n above the constants table: flagged, not hidden
    assert d["above_constants_table"] is True and d["k"] == 2
    assert _get(monkeypatch, [float(i) for i in range(20)], 5).json()["data"]["above_constants_table"] is False


def test_g23_2(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, 3.0], 5)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    assert r.json()["n_found"] == 3 and r.json()["n_required"] == 5


def test_g23_3(monkeypatch):
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:06:30", None, None)]       # readings one minute apart: between reading 7 and 8
    d = _get(monkeypatch, [float(i) for i in range(17)], 5, ev).json()["data"]
    assert d["n_discarded"] == 1 and d["n_partial_discarded"] == 1 and d["n_readings_discarded"] == 2   # readings 6-7 cut by the event
    assert d["k"] == 3 and [s["values"] for s in d["subgroups"]][0] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert d["subgroups"][1]["values"] == [7.0, 8.0, 9.0, 10.0, 11.0]            # no subgroup spans the changeover
    d = _get(monkeypatch, [float(i) for i in range(17)], 5).json()["data"]
    assert d["n_discarded"] == 0 and d["k"] == 3


def test_g23_4():
    t = pd.date_range("2026-01-01", periods=10, freq="min")
    ids = list(range(100, 110))
    vals = [float(i) for i in range(10)]
    ref = sg.sequential_subgroups(ids, t, vals, 5)
    perm = [3, 1, 0, 2, 4, 9, 7, 8, 5, 6]                                      # shuffled input
    shuffled = sg.sequential_subgroups([ids[i] for i in perm], [t[i] for i in perm], [vals[i] for i in perm], 5)
    assert [s.values for s in shuffled.subgroups] == [s.values for s in ref.subgroups]
    # tied timestamps: ordered by MEASUREMENT_ID
    tied = [pd.Timestamp("2026-01-01")] * 4
    r = sg.sequential_subgroups([13, 11, 14, 12], tied, [3.0, 1.0, 4.0, 2.0], 2)
    assert [s.values for s in r.subgroups] == [[1.0, 2.0], [3.0, 4.0]]


def test_g23_5():
    f = measurements_frame([1.0, 2.0, 3.0, 4.0])
    f["SUBGROUP_ID"] = [1.0, 1.0, None, None]
    with pytest.raises(InvalidInput) as e:
        prep.prepare_measurements(f, [192], [], "weekly")
    assert e.value.status_code == 400
    prepared = prep.prepare_measurements(f, [192], [], "column")
    assert prepared.counts.n_unassigned == 2                                    # counted for the plain statistics
    from app.errors import PreconditionFailed
    from app.spc.charts import xbar_r_plot_points
    with pytest.raises(PreconditionFailed) as e:                               # a subgroup chart refuses: 409, no silent fallback
        xbar_r_plot_points(prepared.frame)
    assert e.value.status_code == 409 and e.value.code == "SUBGROUP_ID_MISSING" and e.value.extra["n_missing"] == 2


def test_g23_6(monkeypatch):
    FakeRepo(monkeypatch, values=list(range(50)))
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 10}))
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "n": 5})
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"           # before any grouping
