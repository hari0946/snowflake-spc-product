"""Guardrails item 27: d3(n). One test per guardrail: test_g27_<n>."""
import ast
import pathlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants
from tests.fakes import FakeRepo, chart_row
from tests.test_xbar_r import H

APP = pathlib.Path(__file__).resolve().parents[2] / "app"
PINNED = {"v1": "74e45f7a4560ea29ae2df620da332521a28dfdb0635bfb482634d363434b184c"}


def test_g27_1():
    with TestClient(app) as c:
        for n in ("1", "0", "2.5", "abc", "26", "100"):
            r = c.get(f"/api/v1/constants/{n}")
            assert r.status_code == 400, n
        d = c.get("/api/v1/constants/7").json()["data"]
        assert d["d3"] == constants.d3(7)
    for bad in (1, 0, 26, 2.5, "3"):
        with pytest.raises(ValueError):
            constants.d3(bad)


def test_g27_2(monkeypatch):
    # a failed tolerance aborts the load: the build raises and nothing partial is committed
    before = constants._TABLES
    real = constants._expected_range_squared
    calls = []

    def flaky(n):
        calls.append(n)
        if n == 6:
            raise constants.ConstantsSeedError("did not converge")
        return real(n)

    monkeypatch.setattr(constants, "_expected_range_squared", flaky)
    with pytest.raises(constants.ConstantsSeedError):
        constants._build()
    assert constants._TABLES is before and 6 in calls                              # the live table object is untouched
    assert constants.SEED_TOLERANCE == 1e-10
    monkeypatch.undo()
    with pytest.raises(constants.ConstantsSeedError):
        constants._checked((2.0, 5e-9), "d3 integral")                              # error above 1e-10 is refused
    assert constants._checked((2.0, 5e-11), "d3 integral") == 2.0


def test_g27_3(monkeypatch):
    monkeypatch.setattr(constants, "_expected_range_squared", lambda n: constants._d2(n) ** 2 - 1e-9)    # E[W^2] - d2^2 < 0 from round-off
    with pytest.raises(constants.ConstantsSeedError) as e:
        constants._build()
    assert "cannot be seeded" in str(e.value)                                       # a controlled error, never sqrt of a negative
    monkeypatch.undo()
    assert all(constants.d3(n) > 0 for n in range(2, 26))


def test_g27_4(monkeypatch):
    assert constants.table_fingerprint() == PINNED[constants.CONSTANTS_VERSION]   # new values need a new CONSTANTS_VERSION (and a new pin)
    import pandas as pd
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.5 + (i // 5) * 0.1 for i in range(100)],
                    chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                                    BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201
    stored = fake.inserted_limits[0]
    assert stored["constants_version"] == "v1"
    ucl, cl = stored["ucl"], stored["cl"]
    # the table is later "updated" (a new version): the frozen row keeps its numbers and its version
    monkeypatch.setattr(constants, "CONSTANTS_VERSION", "v2")
    assert fake.inserted_limits[0]["constants_version"] == "v1" and fake.inserted_limits[0]["ucl"] == ucl and fake.inserted_limits[0]["cl"] == cl


def test_g27_5():
    bodies = []
    for path in (APP / "models").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ClassDef) and node.name.endswith(("In", "Body", "Request")):
                for stmt in node.body:
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        if stmt.target.id.lower() in {"d2", "d3", "c4", "a2", "a3", "d3_factor", "d4", "b3", "b4", "e2", "constants", "factors"}:
                            bodies.append(f"{path.name}:{node.name}.{stmt.target.id}")
    assert bodies == [], bodies                                                      # no request body carries constants
    with TestClient(app) as c:
        schema = c.get("/openapi.json").json()
        for path, ops in schema["paths"].items():
            if path.startswith("/api/v1/constants"):
                assert set(ops) == {"get"}, (path, set(ops))
