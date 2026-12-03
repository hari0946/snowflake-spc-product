"""Guardrails item 29: A2 and A3. One test per guardrail: test_g29_<n>."""
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, ConstantsVersionMismatch, InvalidInput, PreconditionFailed
from app.main import app
from app.spc import constants
from app.spc import subgroups as sg
from app.spc.charts_variables import x_bar_chart_with_r
from tests.fakes import FakeRepo, chart_row
from tests.test_xbar_r import H


def test_g29_1():
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/1").status_code == 400
    for bad in (1, 0, 26):
        with pytest.raises(ValueError):
            sg.a2_and_a3(bad)
    with pytest.raises(PreconditionFailed) as e:                                  # sizes 4 and 5 mixed: no single A2 exists
        x_bar_chart_with_r([13.0, 14.0], [3.0, 4.0], [4, 5])
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE"
    # a short trailing subgroup (5, 5, 4) is not a subgroup of the chart: it is left out, so no mixed-size factor is ever used
    from app.spc.charts import xbar_r_plot_points
    from tests.fakes import measurements_frame
    from app.spc.prepare import prepare_measurements
    prepared = prepare_measurements(measurements_frame([float(i) for i in range(14)]), [192], [], "size", 5)
    assert list(xbar_r_plot_points(prepared.frame).n) == [5, 5]


def test_g29_2():
    for bad in (0, -1, float("nan"), float("inf"), 0.5, 7, "3", None, True):
        with pytest.raises(BadArgument) as e:
            sg.a2_and_a3(5, bad)
        assert e.value.status_code == 400 and isinstance(e.value, ValueError)
    a2, a3 = sg.a2_and_a3(5, 2.0)
    assert a2 == pytest.approx(2.0 / (constants.d2(5) * math.sqrt(5)), rel=1e-15)
    for ok in (1, 3, 6, 2.5):
        sg.a2_and_a3(5, ok)


def test_g29_3():
    v = constants.CONSTANTS_VERSION
    assert constants.require_same_version(v, v, v) == v
    with pytest.raises(ConstantsVersionMismatch) as e:
        constants.require_same_version(v, "v0")
    assert e.value.status_code == 409 and e.value.code == "CONSTANTS_VERSION_MISMATCH"
    with pytest.raises(ConstantsVersionMismatch):                                  # d2 from one version, c4 from another
        sg.a2_and_a3(5, 3.0, version="v0")
    assert sg.a2_and_a3(5, 3.0, version=v) == (constants.A2(5), constants.A3(5))


def test_g29_4(monkeypatch):
    broken = {k: dict(t) for k, t in constants._TABLES.items()}
    broken["d2"][5] = 0.0
    monkeypatch.setattr(constants, "_TABLES", broken)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/api/v1/constants/5")
    assert r.status_code == 500 and r.json()["code"] == "CONSTANTS_TABLE_CORRUPT"
    assert set(r.json()) == {"code", "detail"} and "Traceback" not in r.text and "File \"" not in r.text
    with pytest.raises(Exception) as e:
        sg.a2_and_a3(5)
    assert getattr(e.value, "code", None) == "CONSTANTS_TABLE_CORRUPT"
    broken["c4"][6] = float("nan")
    with pytest.raises(Exception) as e:
        constants.c4(6)
    assert getattr(e.value, "code", None) == "CONSTANTS_TABLE_CORRUPT"


def test_g29_5():
    with TestClient(app) as c:
        paths = c.get("/openapi.json").json()["paths"]
    for path, ops in paths.items():
        if path.startswith("/api/v1/constants"):
            assert set(ops) == {"get"}, path
    for name in ("A2", "A3"):
        assert not any(name.lower() == f.lower() for f in __import__("app.models.subgroups", fromlist=["x"]).__dict__.get("__annotations__", {}))
