import asyncio
import json

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import appconfig
from app.db import repo
from app.errors import (InsufficientData, InvalidInput, NotFound, PreconditionFailed,
                        WindowTooLarge, register_error_handlers)
from app.services import measurements
from app.spc.prepare import prepare_measurements


def mk(rows):
    cols = ["MEASUREMENT_ID", "MACHINE_ID", "PRODUCT_ID", "MEASURED_AT", "SUBGROUP_ID",
            "SEQ_IN_SUBGROUP", "VALUE", "QUALITY"]
    df = pd.DataFrame(rows, columns=cols)
    df["MEASURED_AT"] = pd.to_datetime(df["MEASURED_AT"])
    return df


T = "2026-01-01 00:00:"


def test_drop_order_and_counts():
    df = mk([
        (1, "M", "P", T + "00", None, None, 1.0, 192),   # ok
        (2, "M", "P", T + "01", None, None, 2.0, 0),     # bad quality
        (3, "M", "P", T + "02", None, None, 3.0, 192),   # excluded
        (4, "M", "P", T + "03", None, None, None, 192),  # null value
        (5, "M", "P", T + "04", None, None, None, 0),    # bad quality AND null -> excluded once
        (6, "M", "P", T + "05", None, None, 6.0, None),  # NULL quality -> excluded
        (7, "M", "P", T + "06", None, None, 7.0, 192),   # ok
    ])
    r = prepare_measurements(df, [192], [3], "size", size=2)
    c = r.counts
    assert (c.n_fetched, c.n_excluded, c.n_null, c.n_used) == (7, 4, 1, 2)
    assert r.frame["VALUE"].dtype == "float64"
    assert r.frame["MEASUREMENT_ID"].tolist() == [1, 7]


def test_size_mode_per_machine_product_and_incomplete():
    df = mk([
        (1, "A", "P", T + "00", None, None, 1.0, 1), (2, "B", None, T + "01", None, None, 9.0, 1),
        (3, "A", "P", T + "02", None, None, 2.0, 1), (4, "A", "P", T + "03", None, None, 3.0, 1),
    ])
    r = prepare_measurements(df, [1], [], "size", size=2)
    f = r.frame.set_index("MEASUREMENT_ID")
    assert f.loc[1, "SUBGROUP_KEY"] == f.loc[3, "SUBGROUP_KEY"] != f.loc[4, "SUBGROUP_KEY"]
    assert f["SEQ_IN_SUBGROUP"].to_dict() == {1: 1, 2: 1, 3: 2, 4: 1}
    assert f["SUBGROUP_INCOMPLETE"].to_dict() == {1: False, 2: True, 3: False, 4: True}
    assert r.counts.n_incomplete_subgroups == 2 and r.counts.n_unassigned == 0


def test_time_mode_epoch_aligned():
    df = mk([
        (1, "M", "P", T + "01", None, None, 1.0, 1), (2, "M", "P", T + "09", None, None, 2.0, 1),
        (3, "M", "P", T + "10", None, None, 3.0, 1),
    ])
    r = prepare_measurements(df, [1], [], "time", seconds=10)
    f = r.frame.set_index("MEASUREMENT_ID")
    assert f.loc[1, "SUBGROUP_KEY"] == f.loc[2, "SUBGROUP_KEY"] != f.loc[3, "SUBGROUP_KEY"]
    assert f["SEQ_IN_SUBGROUP"].to_dict() == {1: 1, 2: 2, 3: 1}


def test_column_mode_leaves_null_unassigned_and_keeps_existing():
    df = mk([(1, "M", "P", T + "00", "g1", 1, 1.0, 1), (2, "M", "P", T + "01", None, None, 2.0, 1)])
    r = prepare_measurements(df, [1], [], "column")
    assert r.frame["SUBGROUP_KEY"].iloc[0] == "g1" and pd.isna(r.frame["SUBGROUP_KEY"].iloc[1])
    assert r.counts.n_unassigned == 1


def test_mixed_rows_only_null_ones_are_built():
    df = mk([(1, "M", "P", T + "00", "g1", 1, 1.0, 1), (2, "M", "P", T + "01", None, None, 2.0, 1)])
    r = prepare_measurements(df, [1], [], "size", size=5)
    assert r.frame["SUBGROUP_KEY"].iloc[0] == "g1"
    assert r.frame["SUBGROUP_KEY"].iloc[1].startswith("auto:")


@pytest.mark.parametrize("mode,size,sec", [("bogus", 1, 1), ("size", None, None), ("size", 0, None),
                                           ("size", 2.5, None), ("time", None, 0), ("time", None, None)])
def test_invalid_config(mode, size, sec):
    with pytest.raises(ValueError):
        prepare_measurements(mk([(1, "M", "P", T + "00", None, None, 1.0, 1)]), [1], [], mode, size, sec)


# ---- service ----

def _chart(mode="size", size=2, secs=None):
    return {"PARAM_ID": 7, "SUBGROUP_MODE": mode, "SUBGROUP_SIZE": size, "SUBGROUP_SECONDS": secs}


CH = _chart()


def _patch(monkeypatch, rows_df, chart_df, excl_ids, max_rows=None):
    cfg = {"GOOD_QUALITY_CODES": [1]}
    if max_rows:
        cfg["MAX_ROWS"] = max_rows
    monkeypatch.setenv("APP_CONFIG", json.dumps(cfg))
    seen = {}

    async def meas(*a):
        seen["limit"] = a[-1]
        return repo.FrameResult(rows_df, "q2")

    async def excl(*a): return repo.FrameResult(pd.DataFrame({"MEASUREMENT_ID": excl_ids}), "q3")

    monkeypatch.setattr(repo, "fetch_measurements", meas)
    monkeypatch.setattr(repo, "select_exclusion_ids", excl)
    async def corr(*a): return repo.FrameResult(pd.DataFrame(columns=["MEASUREMENT_ID", "NEW_VALUE"]), "q4")
    monkeypatch.setattr(repo, "select_corrections", corr)
    return seen


def test_service_happy_path(monkeypatch):
    df = mk([(i, "M", "P", T + f"{i:02d}", None, None, float(i), 1) for i in range(1, 6)])
    seen = _patch(monkeypatch, df, _chart(), [2])
    res = asyncio.run(measurements.load_measurements(CH, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")))
    assert seen["limit"] == 200_001
    assert res.query_ids == ["q2", "q4", "q3"]
    assert (res.counts.n_fetched, res.counts.n_excluded, res.counts.n_used) == (5, 1, 4)


def test_service_window_too_large(monkeypatch):
    df = mk([(i, "M", "P", T + f"{i:02d}", None, None, 1.0, 1) for i in range(1, 5)])
    _patch(monkeypatch, df, _chart(), [], max_rows=3)
    with pytest.raises(WindowTooLarge):
        asyncio.run(measurements.load_measurements(CH, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")))


def test_error_bodies():
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/x")
    async def x(): raise WindowTooLarge(3)

    @app.get("/n")
    async def n(): raise InsufficientData(3, 5)

    @app.get("/c")
    async def c(): raise PreconditionFailed("LIMITS_NOT_FROZEN", "Freeze limits first")

    @app.get("/i")
    async def i(): raise InvalidInput("bad")

    @app.get("/u")
    async def u(): raise NotFound("no such chart")

    cl = TestClient(app)
    assert cl.get("/n").status_code == 422
    assert cl.get("/n").json() == {"code": "INSUFFICIENT_DATA", "detail": "Found 3 usable rows, at least 5 required",
                                   "n_found": 3, "n_required": 5}
    assert cl.get("/c").status_code == 409 and cl.get("/c").json()["code"] == "LIMITS_NOT_FROZEN"
    assert cl.get("/i").status_code == 400 and cl.get("/u").status_code == 404
    r = cl.get("/x")
    assert r.status_code == 422
    assert r.json() == {"code": "WINDOW_TOO_LARGE", "detail": "Window has more than 3 rows", "max_rows": 3}


def test_app_config_requires_good_quality_codes(monkeypatch):
    monkeypatch.setenv("APP_CONFIG", '{"warehouse": "W"}')
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_app_config()
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192]}')
    assert appconfig.get_app_config().max_rows == 200_000


def test_finite_or_none():
    import math
    from app.spc.numeric import finite_or_none

    assert finite_or_none(1.5, "X") == (1.5, None)
    assert finite_or_none(math.nan, "ZERO_SIGMA") == (None, "ZERO_SIGMA")
    assert finite_or_none(math.inf, "ZERO_SIGMA") == (None, "ZERO_SIGMA")
    assert finite_or_none(None, "NO_DATA") == (None, "NO_DATA")


def test_nan_never_serialised():
    from pydantic import BaseModel
    from fastapi import FastAPI

    class M(BaseModel):
        cpk: float | None
        cpk_reason_code: str | None

    a = FastAPI()

    @a.get("/m", response_model=M)
    async def m():
        return {"cpk": float("nan"), "cpk_reason_code": None}

    text = TestClient(a).get("/m").text
    assert "NaN" not in text and "Infinity" not in text
