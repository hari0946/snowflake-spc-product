import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import mean
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/mean"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None, excluded=(), **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.excluded_ids = list(excluded)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line ----

def test_sample_a():
    assert float(SAMPLE_A.sum()) == 135.0 and len(SAMPLE_A) == 10
    assert_close(mean(SAMPLE_A), 13.5, TOL)


def test_single_reading():
    assert_close(mean([7.25]), 7.25, TOL)


def test_identical_readings():
    assert_close(mean([4.2] * 7), 4.2, TOL)


def test_full_precision_float64():
    assert_close(mean([0.1, 0.2, 0.4]), 0.2333333333333333, 1e-15)  # not rounded (quality gate 1.3)
    assert_close(mean([1e9 + 0.5, 1e9 - 0.5, 1e9]), 1e9, TOL)
    assert_close(mean(np.full(100_000, 0.1)), 0.1, TOL)


def test_empty_and_invalid():
    with pytest.raises(InsufficientData) as e:
        mean([])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        mean([1.0, float("nan")])
    with pytest.raises(ValueError):
        mean([[1.0]])


# ---- route ----

def test_route_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, TARGET=13.0)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"param_id": 1, "uom": "mm", "n": 10, "mean": 13.5, "target": 13.0,
                 "deviation_from_target": 0.5, "hint": None}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (10, 0, 0)


def test_route_single_reading_has_hint(monkeypatch):
    r, _ = get(monkeypatch, [7.25])
    d = r.json()["data"]
    assert r.status_code == 200 and d["n"] == 1 and d["hint"] == "single reading"
    assert_close(d["mean"], 7.25, TOL)


def test_route_with_one_excluded_row(monkeypatch):
    r, _ = get(monkeypatch, [12, 15, 99], excluded=[1002])     # 99 is MEASUREMENT_ID 1002
    d, m = r.json()["data"], r.json()["meta"]
    assert_close(d["mean"], 13.5, TOL) and d["n"] == 2
    assert m["n_excluded"] == 1 and m["n_used"] == 2


def test_route_target_missing_gives_null_deviation_without_error(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A)
    d = r.json()["data"]
    assert r.status_code == 200 and d["target"] is None and d["deviation_from_target"] is None


def test_route_deviation_is_rounded_and_negative_allowed(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, TARGET=14.2)
    assert r.json()["data"]["deviation_from_target"] == -0.7


def test_route_null_uom_is_empty_string(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, UOM=None)
    assert r.json()["data"]["uom"] == ""


def test_route_no_readings_is_422(monkeypatch):
    r, _ = get(monkeypatch, [])
    assert r.status_code == 422
    assert r.json() == {"code": "INSUFFICIENT_DATA", "detail": "Found 0 usable rows, at least 1 required",
                        "n_found": 0, "n_required": 1}


def test_route_all_rows_excluded_is_422(monkeypatch):
    r, _ = get(monkeypatch, [12, 15], excluded=[1000, 1001])
    assert r.status_code == 422 and r.json()["n_found"] == 0


def test_route_filters_and_errors(monkeypatch):
    r, fake = get(monkeypatch, SAMPLE_A, {"product_id": "P9"})
    assert r.status_code == 200 and fake.last_measurement_args == (1, "M1", "P9")
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/mean", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
        assert c.get(URL, params={"from": Q["from"], "machine_id": "M1", "product_id": "P1"}).status_code == 400
        assert c.get("/api/v1/parameters/x/stats/mean", params=Q).status_code == 400


def test_route_window_too_large(monkeypatch):
    monkeypatch.setenv("APP_CONFIG", "")
    fake = FakeRepo(monkeypatch, values=SAMPLE_A)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"


def test_empty_untyped_frame_from_the_database_is_handled():
    """A zero-row result can arrive with object dtypes; cleaning must not fail on it."""
    import pandas as pd
    from app.spc.prepare import prepare_measurements
    cols = ["MEASUREMENT_ID", "PARAM_ID", "MACHINE_ID", "PRODUCT_ID", "MEASURED_AT", "SUBGROUP_ID",
            "SEQ_IN_SUBGROUP", "VALUE", "QUALITY"]
    out = prepare_measurements(pd.DataFrame({c: pd.Series([], dtype=object) for c in cols}), [192], [], "column")
    assert out.counts.n_used == 0 and len(out.frame) == 0
    with pytest.raises(InsufficientData):
        mean(out.frame["VALUE"].to_numpy(dtype="float64"))


def test_route_target_query_param_overrides_and_is_not_stored(monkeypatch):
    r, fake = get(monkeypatch, SAMPLE_A, {"target": "13"})            # stored TARGET is null
    d = r.json()["data"]
    assert d["target"] == 13.0 and d["deviation_from_target"] == 0.5
    r2, _ = get(monkeypatch, SAMPLE_A)                                # next call without it: back to the stored value
    assert r2.json()["data"]["target"] is None and r2.json()["data"]["deviation_from_target"] is None


def test_route_target_query_param_wins_over_stored_target(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, {"target": "14.2"}, TARGET=10.0)
    d = r.json()["data"]
    assert d["target"] == 14.2 and d["deviation_from_target"] == -0.7


def test_route_target_zero_and_negative_are_valid(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, {"target": "0"})
    assert r.json()["data"]["target"] == 0.0 and r.json()["data"]["deviation_from_target"] == 13.5
    r, _ = get(monkeypatch, SAMPLE_A, {"target": "-1.5"})
    assert r.json()["data"]["deviation_from_target"] == 15.0


@pytest.mark.parametrize("bad", ["abc", "nan", "inf"])
def test_route_target_must_be_a_finite_number(monkeypatch, bad):
    r, _ = get(monkeypatch, SAMPLE_A, {"target": bad})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    params = {k: v for k, v in Q.items() if k != missing}
    with TestClient(app) as c:
        r = c.get(URL, params=params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and missing in r.json()["detail"]


@pytest.mark.parametrize("empty", ["machine_id", "product_id"])
def test_empty_machine_or_product_is_rejected(monkeypatch, empty):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get(URL, params={**Q, empty: ""}).status_code == 400
