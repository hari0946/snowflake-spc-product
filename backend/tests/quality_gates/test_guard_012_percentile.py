"""Guardrails item 12: Percentile. One test per guardrail: test_g12_<n>."""
import ast
import pathlib

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/percentile"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
APP = pathlib.Path(__file__).resolve().parents[2] / "app"


def _get(monkeypatch, values, query):
    FakeRepo(monkeypatch, values=values)
    base = "&".join(f"{k}={v}" for k, v in Q.items())
    with TestClient(app) as c:
        return c.get(f"{URL}?{base}{query}")


def test_g12_1(monkeypatch):
    for q, named in (("&p=101", "101"), ("&p=-5", "-5"), ("&p=nan", "nan"), ("&p=abc", "abc"), ("&p=inf", "inf"), ("", "p")):
        r = _get(monkeypatch, [1, 2, 3, 4, 5], q)
        assert r.status_code == 400, (q, r.status_code, r.text)
        b = r.json()
        assert set(b) >= {"code", "detail"} and named.lower() in str(b["detail"]).lower(), (q, b)


def test_g12_2(monkeypatch):
    for vals in ([], [3.0]):
        r = _get(monkeypatch, vals, "&p=50")
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA", vals
    assert _get(monkeypatch, [3.0, 5.0], "&p=50").status_code == 200


def test_g12_3(monkeypatch):
    a = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25").json()["data"]["values"][0]["value"]
    b = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25.0").json()["data"]["values"][0]["value"]
    assert a == b == 2.0
    r = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25%25")
    assert r.status_code == 400 and "25%" in r.json()["detail"]
    r = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25&p=75")
    assert [v["value"] for v in r.json()["data"]["values"]] == [2.0, 4.0]


def test_g12_4():
    """No module calls numpy.percentile / quantile with a method other than the product's linear (type 7)."""
    bad = []
    for path in APP.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in ("percentile", "quantile", "nanpercentile", "nanquantile") \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
                kw = {k.arg: k.value for k in node.keywords}
                for key in ("method", "interpolation"):
                    if key in kw and not (isinstance(kw[key], ast.Constant) and kw[key].value == "linear"):
                        bad.append(f"{path.relative_to(APP)}:{node.lineno}")
    assert bad == [], bad
    # the shared function agrees with numpy's default on a spread of ps
    from app.spc import basic_stats
    x = np.random.default_rng(1).normal(size=57)
    res = basic_stats.percentile(x, [5, 25, 50, 75, 95])
    assert np.allclose([v.value for v in res.values], np.percentile(x, [5, 25, 50, 75, 95]), rtol=0, atol=1e-12)
    q = basic_stats.quartiles_and_iqr(x)
    assert abs(q.q1 - res.values[1].value) < 1e-12 and abs(q.q3 - res.values[3].value) < 1e-12


def test_g12_5(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 4.0, 5.0], "&p=50")
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 5 and d["values"][0]["value"] == 3.0 and m["n_null"] == 2
