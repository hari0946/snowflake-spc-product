"""Guardrails item 7: Population variance and standard deviation. One test per guardrail: test_g7_<n>."""
import ast
import pathlib

from fastapi.testclient import TestClient

from app.main import app
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/population-variance"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
APP = pathlib.Path(__file__).resolve().parents[2] / "app"
FORBIDDEN = {"population_variance_and_standard_deviation", "PopulationResult", "variance_pop", "stddev_pop"}
ALLOWED = {APP / "spc" / "basic_stats.py", APP / "services" / "basic_stats.py", APP / "models" / "basic_stats.py"}


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def _uses(path: pathlib.Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.alias):
            found.add(node.name.split(".")[-1])
        elif isinstance(node, ast.arg):
            found.add(node.arg)
    return found & FORBIDDEN


def test_g7_1():
    offenders = {}
    for path in APP.rglob("*.py"):
        if path in ALLOWED:
            continue
        hit = _uses(path)
        if hit:
            offenders[str(path.relative_to(APP))] = sorted(hit)
    assert offenders == {}, offenders                       # limits, capability, charts, msa, ...: none may touch the population form
    for name in ("capability.py", "charts.py", "charts_variables.py", "sigma.py", "subgroups.py"):
        assert (APP / "spc" / name).exists()                # the scan really covered the limit/capability modules
    sigma_src = (APP / "spc" / "sigma.py").read_text(encoding="utf8")
    assert "population" not in sigma_src.lower().replace("population-free", "")


def test_g7_2(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["basis"] == "population"
    assert d["variance_pop"] == 4.0 and d["stddev_pop"] == 2.0
    assert d["variance_sample"] is not None and d["variance_sample"] != d["variance_pop"]


def test_g7_3(monkeypatch):
    r = _get(monkeypatch, [])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    r = _get(monkeypatch, [6.5])
    d = r.json()["data"]
    assert r.status_code == 200 and d["variance_pop"] == 0.0 and d["stddev_pop"] == 0.0
    assert d["hint"] == "single reading" and d["basis"] == "population"


def test_g7_4(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), float("-inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["variance_pop"] == (8.0 / 3.0) and m["n_null"] == 3
