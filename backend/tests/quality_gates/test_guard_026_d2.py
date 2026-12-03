"""Guardrails item 26: d2(n). One test per guardrail: test_g26_<n>."""
import ast
import pathlib

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants

APP = pathlib.Path(__file__).resolve().parents[2] / "app"


def test_g26_1():
    with TestClient(app) as c:
        for n in ("1", "0", "-4", "2.5", "x"):
            r = c.get(f"/api/v1/constants/{n}")
            assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
        r = c.get("/api/v1/constants/26")
        assert r.status_code == 400 and "S" in r.json()["detail"] and "S-based sigma" in r.json()["detail"]
        assert c.get("/api/v1/constants/25").status_code == 200


def test_g26_2():
    assert constants.CONSTANTS_VERSION
    hits = []
    for folder in ("api", "services"):
        for path in (APP / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    if abs(node.value - 1.128) < 2e-3 or abs(node.value - 2.326) < 2e-3:
                        hits.append(f"{path.relative_to(APP)}:{node.lineno} = {node.value}")
    assert hits == [], hits                                                         # d2 / z values come from the constants module
    with TestClient(app) as c:
        d = c.get("/api/v1/constants/2").json()
        assert d["meta"]["constants_version"] == constants.CONSTANTS_VERSION and d["data"]["version"] == constants.CONSTANTS_VERSION


def test_g26_3(monkeypatch):
    # an integration that does not converge blocks the release: it raises, there is no approximate value
    monkeypatch.setattr(constants.integrate, "quad", lambda *a, **k: (1.128, 1e-3))
    with pytest.raises(constants.ConstantsSeedError):
        constants._d2(2)
    monkeypatch.undo()
    with pytest.raises(constants.ConstantsSeedError):
        constants._checked((1.0, float("nan")), "x")
    with pytest.raises(constants.ConstantsSeedError):
        constants._checked((float("nan"), 0.0), "x")
    assert constants.published_table_mismatches() == []                           # the shipped table agrees with the published values
    assert abs(constants.d2(2) - 2 / 3.141592653589793 ** 0.5) < 1e-10             # and run-time lookups only read the table


def test_g26_4():
    with TestClient(app) as c:
        for url in ("/api/v1/constants/5", "/api/v1/constants/c4", "/api/v1/constants"):
            for method in ("put", "post", "patch", "delete"):
                r = c.request(method.upper(), url, json={"d2": 1.0})
                assert r.status_code in (404, 405), (method, url, r.status_code)
    import types
    assert isinstance(constants._TABLES, types.MappingProxyType) and isinstance(constants._TABLES["d2"], types.MappingProxyType)
    with pytest.raises(TypeError):
        constants._TABLES["d2"][5] = 9.9


def test_g26_5():
    for bad in ("5", "5.0", 5.0, 5.5, None, True, [5]):
        with pytest.raises(ValueError):
            constants.d2(bad)
    assert constants.d2(5) == constants._TABLES["d2"][5]
    import numpy as np
    assert constants.d2(np.int64(5)) == constants.d2(5)
