"""Guardrails item 55: Pre-control chart. One test per guardrail: test_g55_<n>."""
import inspect
import pathlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from app.spc.charts_variables import pre_control_chart as pc
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/pre-control"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
OP = {"X-User": "olga", "X-Role": "operator"}


def _call(monkeypatch, values, method="get", url=URL, headers=None, events=(), **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    fake.events = list(events)
    with TestClient(app) as c:
        r = c.request(method.upper(), url, params=Q, headers=headers)
    return r, fake


def test_g55_1(monkeypatch):
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        assert _call(monkeypatch, [13.0], LSL=lsl, USL=usl)[0].status_code == 400
    r, _ = _call(monkeypatch, [13.0], LSL=8.0, USL=None, IS_ONE_SIDED=True, TARGET=None)
    assert r.status_code == 409 and r.json()["code"] == "TARGET_MISSING"
    d = _call(monkeypatch, [11.0, 17.0], LSL=None, USL=20.0, IS_ONE_SIDED=True, TARGET=10.0)[0].json()["data"]
    assert d["pc_high"] == 15.0 and d["pc_low"] is None                              # halfway between the target (10) and the limit (20)
    d = _call(monkeypatch, [11.0], LSL=2.0, USL=None, IS_ONE_SIDED=True, TARGET=10.0)[0].json()["data"]
    assert d["pc_low"] == 6.0 and d["pc_high"] is None


def test_g55_2(monkeypatch):
    for bad in (float("nan"), float("inf"), "abc"):
        r, _ = _call(monkeypatch, [13.0], LSL=bad, USL=19.0)
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
        r, _ = _call(monkeypatch, [13.0], LSL=8.0, USL=bad)
        assert r.status_code == 400, bad
    d = _call(monkeypatch, [13.0], LSL=8.0, USL=19.0)[0].json()["data"]
    assert (d["pc_low"], d["pc_high"]) == (10.75, 16.25) and 19.0 - 8.0 > 0


def test_g55_3(monkeypatch):
    r, fake = _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers=OP, LSL=8.0, USL=19.0)
    assert r.status_code == 201, r.text
    assert fake.signal_calls == [] and fake.stored_signals == []                      # insert_signals is never called
    assert [x["decision"] for x in fake.precontrol_log][-1] == "qualified" and r.json()["data"]["n_logged"] == len(fake.precontrol_log) >= 5
    src = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    text = src[src.index("async def insert_precontrol_decisions"):][:1200].split("async def insert_notice")[0]
    sql = text[text.index("def work"):]                                                # the statements, not the docstring
    assert "CTRL_SIGNAL" not in sql and "INSERT INTO CTRL_PRECONTROL_DECISION" in sql
    r, fake = _call(monkeypatch, [13.0], method="get", LSL=8.0, USL=19.0)               # the GET stores nothing at all
    assert r.status_code == 200 and fake.precontrol_log == []


def test_g55_4():
    vals = [13.0] * 5 + [17.0, 17.5] + [13.0] * 3                                      # qualified, then a yellow-yellow pair across a break
    seg = [0] * 5 + [0, 1] + [1] * 3
    a = pc(vals, 8.0, 19.0)
    b = pc(vals, 8.0, 19.0, None, seg)
    assert any(d == "adjust" for _, d in a.decisions)                                  # without the break the pair is judged
    assert not any(d in ("adjust", "stop_variation") for _, d in b.decisions)          # a pair across the break is rejected
    assert [d for i, d in b.decisions if i >= 7] == ["qualifying"] * 3                 # and the process must qualify again
    with pytest.raises(ValueError):
        pc(vals, 8.0, 19.0, None, [0, 1])


def test_g55_4b(monkeypatch):
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:05:30", None, None)]
    vals = [13.0] * 5 + [17.0, 17.5, 13.0, 13.0, 13.0]
    d = _call(monkeypatch, vals, events=ev, LSL=8.0, USL=19.0)[0].json()["data"]
    assert not any(x["decision"] in ("adjust", "stop_variation") for x in d["decisions"])


def test_g55_5(monkeypatch):
    r, _ = _call(monkeypatch, [13.0, float("nan"), 13.0, float("inf"), 13.0, 13.0, 13.0, 13.0], LSL=8.0, USL=19.0)
    d, m = r.json()["data"], r.json()["meta"]
    assert m["n_null"] == 2 and len(d["points"]) == 6 and all(np.isfinite(p["value"]) for p in d["points"])


def test_g55_6(monkeypatch):
    r, fake = _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers=OP, LSL=8.0, USL=19.0)
    assert r.status_code == 201
    assert fake.precontrol_log and all(x["logged_by"] == "olga" for x in fake.precontrol_log)
    assert [a["actor"] for a in fake.audit_log if a["action"] == "PRECONTROL_LOGGED"] == ["olga"]
    assert _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", LSL=8.0, USL=19.0)[0].status_code == 401
    assert _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers={"X-User": "v", "X-Role": "viewer"}, LSL=8.0, USL=19.0)[0].status_code == 403
    src = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    block = src[src.index("async def insert_precontrol_decisions"):][:1200]
    assert "%(p)s" in block and "%(d)s" in block and ".format(" not in block and "+ r[" not in block      # bound parameters only
