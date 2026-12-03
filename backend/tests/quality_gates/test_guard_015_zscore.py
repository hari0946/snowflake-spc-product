"""Guardrails item 15: Z-score. One test per guardrail: test_g15_<n>."""
import ast
import copy
import pathlib

import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput
from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo, chart_row
from tests.test_zscore import W, limit_row

URL = "/api/v1/parameters/1/zscores"
APP = pathlib.Path(__file__).resolve().parents[2] / "app"


def _get(monkeypatch, values, params, limits=None):
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(), limits=limits)
    with TestClient(app) as c:
        return c.get(URL, params={**W, **params}), fake


def test_g15_1(monkeypatch):
    r, _ = _get(monkeypatch, [5.0, 6.0], {"mode": "baseline", "chart_id": 10}, [limit_row(1, "2026-01-01", sigma=0.0)])
    d = r.json()["data"]
    assert r.status_code == 200 and d["reason_code"] == "ZERO_VARIANCE" and all(p["z"] is None for p in d["points"])
    assert "Infinity" not in r.text and "NaN" not in r.text
    r, _ = _get(monkeypatch, [4.0, 4.0, 4.0], {"mode": "descriptive"})
    assert r.json()["data"]["reason_code"] == "ZERO_VARIANCE" and all(p["z"] is None for p in r.json()["data"]["points"])


def test_g15_2(monkeypatch):
    for bad in ("other", "", "Baseline"):
        r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": bad})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": "baseline", "chart_id": 10}, [])
    assert r.status_code == 404 and r.json()["code"] == "LIMITS_NOT_FOUND"


def test_g15_3(monkeypatch):
    r, _ = _get(monkeypatch, [1.0, 2.0, 4.0], {"mode": "descriptive"})
    assert r.json()["data"]["hint"] == "not valid for outlier testing"
    r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": "baseline", "chart_id": 10}, [limit_row(1, "2026-01-01")])
    assert r.json()["data"]["hint"] is None
    # rule engines cannot call the descriptive reference: nothing in rules / signals code imports it
    names = {"descriptive_reference", "z_score"}
    for rel in ("spc/rules.py", "services/rules.py", "services/signals.py", "api/rules.py"):
        path = APP / rel
        if not path.exists():
            continue
        used = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.alias):
                used.add(node.name.split(".")[-1])
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.Name):
                used.add(node.id)
        assert not (used & names), (rel, used & names)
    assert (APP / "spc" / "rules.py").exists()


def test_g15_4():
    for bad in ("abc", None, float("nan"), float("inf")):
        with pytest.raises((InvalidInput, ValueError)) as e:
            basic_stats.z_score(bad, 10.0, 2.0)
        if bad in ("abc", None):
            assert isinstance(e.value, InvalidInput) and e.value.status_code == 400
    with pytest.raises(InvalidInput):
        basic_stats.z_score([1.0, "x"], 10.0, 2.0)
    with pytest.raises(InsufficientData) as e:
        basic_stats.descriptive_reference([5.0])
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    r, _ = _get(monkeypatch=None, values=None, params=None) if False else (None, None)


def test_g15_5(monkeypatch):
    rows = [limit_row(1, "2026-01-01")]
    before = copy.deepcopy(rows)
    r, fake = _get(monkeypatch, [12.0, 15.0], {"mode": "baseline", "chart_id": 10}, rows)
    assert r.status_code == 200
    assert fake.limits == before and fake.inserted_limits == []                      # the frozen row is read, never rewritten
    assert r.json()["data"]["mean"] == 13.5
