"""Guardrails item 30: D3 and D4. One test per guardrail: test_g30_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.errors import ConstantsVersionMismatch
from app.main import app
from app.models import charts as charts_models
from app.models import subgroups as sub_models
from app.spc import constants
from app.spc import subgroups as sg
from app.spc.series import SeriesLimit, assemble_spread_series


def test_g30_1():
    with TestClient(app) as c:
        for n in ("1", "0", "26", "2.5", "abc"):
            assert c.get(f"/api/v1/constants/{n}").status_code == 400, n
    for bad in (1, 0, 26, 2.5):
        with pytest.raises(ValueError):
            sg.d3_and_d4(bad)
    assert sg.d3_and_d4(25)[1] > 1


def test_g30_2():
    """Every response model that carries a D3 / a spread LCL also carries lcl_is_clamped."""
    checked = 0
    for mod in (sub_models, charts_models):
        for obj in vars(mod).values():
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel:
                fields = set(obj.model_fields)
                if "D3" in fields or "d3_factor" in fields:
                    assert "lcl_is_clamped" in fields, obj.__name__
                    checked += 1
    assert checked >= 1
    spread = charts_models.SpreadLimitOut
    assert "lcl_is_clamped" in spread.model_fields
    with TestClient(app) as c:
        for n in (2, 5, 6, 7, 25):
            d = c.get(f"/api/v1/constants/{n}").json()["data"]
            assert "lcl_is_clamped" in d and d["lcl_is_clamped"] is (n <= 6)
            assert (d["D3"] == 0.0) is d["lcl_is_clamped"]


def test_g30_3():
    t = pd.date_range("2026-01-01", periods=4, freq="h")
    lim = SeriesLimit(7, 14.0, 17.0, 11.0, 0.7691, "rbar", False, None, None, None, False, False, None)
    ranges = np.array([4.0, 0.0, 4.0, 9.5])                                  # the second subgroup range is 0
    pts, rows, in_control = assemble_spread_series(np.arange(4), np.arange(1, 5), t, ranges, np.array([5, 5, 5, 5]), [lim], "inclusive", "range")
    assert rows[0]["lcl_is_clamped"] is True and rows[0]["lcl"] == 0.0
    assert pts[1]["signals"] == []                                          # R = 0 on a clamped LCL: no lower-limit signal, even inclusive
    assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"])
    assert any(s["side"] == "UPPER" for s in pts[3]["signals"])               # the upper side still works
    # n = 7: D3 > 0 is a real statistical limit, so a tiny range may signal low
    lim7 = SeriesLimit(8, 14.0, 17.0, 11.0, 0.7, "rbar", False, None, None, None, False, False, None)
    pts7, rows7, _ = assemble_spread_series(np.arange(2), np.arange(1, 3), t[:2], np.array([0.0, 3.0]), np.array([7, 7]), [lim7], "strict", "range")
    assert rows7[0]["lcl_is_clamped"] is False and pts7[0]["signals"] and pts7[0]["signals"][0]["side"] == "LOWER"


def test_g30_4():
    schema = sub_models.ConstantsOut.model_json_schema()["properties"]
    assert schema["D3"]["minimum"] == 0 and schema["B3"]["minimum"] == 0
    assert charts_models.SpreadLimitOut.model_json_schema()["properties"]["lcl"]["minimum"] == 0
    for n in range(2, 26):
        assert constants.D3(n) >= 0.0 and constants.B3(n) >= 0.0               # a negative LCL factor cannot exist
        assert not np.signbit(constants.D3(n))


def test_g30_5():
    v = constants.CONSTANTS_VERSION
    assert sg.d3_and_d4(5, version=v) == sg.d3_and_d4(5)
    with pytest.raises(ConstantsVersionMismatch):
        sg.d3_and_d4(5, version="v0")
    with TestClient(app) as c:
        assert c.get("/api/v1/constants/5", params={"version": "v0"}).status_code == 404            # an unknown version is refused, not mixed
        d = c.get("/api/v1/constants/5").json()
        assert d["data"]["version"] == d["meta"]["constants_version"] == v
