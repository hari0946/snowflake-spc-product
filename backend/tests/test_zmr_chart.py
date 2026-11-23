import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.main import app
from app.spc import constants
from app.spc.charts_variables import ProductEstimate, product_estimates, short_run_chart_z_mr as zmr
from tests.fakes import FakeRepo, chart_row
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
EST = {"A": ProductEstimate("A", 50.0, 2.0, 10, "historical", True),
       "B": ProductEstimate("B", 80.0, 4.0, 10, "historical", True),
       "Z": ProductEstimate("Z", 10.0, 0.0, 10, "historical", True)}


def test_the_row_example():
    r = zmr([53.0, 76.0], ["A", "B"], EST)
    assert_close(r.z[0], 1.5, 1e-9)
    assert_close(r.z[1], -1.0, 1e-9)
    assert_close(r.mr_z[1], 2.5, 1e-9) and r.mr_z[0] is None
    assert r.mr_z[1] < constants.D4(2) * constants.d2(2)                                       # 2.5 is below 3.686
    assert_close(constants.D4(2) * constants.d2(2), 3.686, 1e-3)
    assert r.target == [50.0, 80.0] and r.sigma_p == [2.0, 4.0] and r.evaluated == [True, True]


def test_sigma_zero_gives_null_z_with_zero_variance():
    r = zmr([11.0, 53.0, 54.0], ["Z", "A", "A"], EST)
    assert r.z[0] is None and r.reason[0] == "ZERO_VARIANCE" and r.evaluated[0] is False
    assert r.mr_z[0] is None and r.mr_z[1] is None and r.mr_z[2] == pytest.approx(0.5)         # MR skips the null point


def test_missing_baseline_product():
    r = zmr([53.0, 7.0, 54.0], ["A", "C", "A"], EST)
    assert r.z[1] is None and r.reason[1] == "NO_BASELINE" and r.missing_baseline == ["C"]
    assert_close(r.mr_z[2], 0.5, 1e-9)                                                          # |2.0 - 1.5| across the skipped point
    assert zmr([1.0], [None], EST).missing_baseline == [None]


def test_product_estimates():
    rng = np.random.default_rng(3)
    a = list(50 + rng.normal(0, 2, 8))
    vals = a + [80.0, 81.0, 79.0]                                      # product B has 3 readings
    est = product_estimates(vals, ["A"] * 8 + ["B"] * 3)
    ea = est["A"]
    assert ea.evaluable and ea.sigma_source == "by_product" and ea.n == 8
    assert_close(ea.target, float(np.mean(a)), 1e-12)
    assert_close(ea.sigma, float(np.mean(np.abs(np.diff(a)))) / 1.1283791670955126, 1e-12)
    assert est["B"].evaluable is False and est["B"].sigma is None and est["B"].n == 3
    hist = product_estimates(vals, ["A"] * 8 + ["B"] * 3, {"B": (80.0, 1.0), "D": (5.0, 2.0)})
    assert hist["B"].sigma_source == "historical" and hist["B"].evaluable and hist["B"].sigma == 1.0
    assert hist["D"].n == 0 and hist["D"].evaluable and hist["A"].sigma_source == "by_product"


def test_historical_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_zmr_historical() == {}
    monkeypatch.setenv("APP_CONFIG", json.dumps({"ZMR_HISTORICAL": {"A": {"target": 50, "sigma": 2}}}))
    assert appconfig.get_zmr_historical() == {"A": (50.0, 2.0)}
    for bad in ({"A": {"target": 50}}, {"A": {"target": 50, "sigma": -1}}, [1]):
        monkeypatch.setenv("APP_CONFIG", json.dumps({"ZMR_HISTORICAL": bad}))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_zmr_historical()


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="ZMR", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, values, products, historical=None, limits=None, ch=None):
    fake = FakeRepo(monkeypatch, values=values, chart=ch or chart(), limits=limits or [])
    cfg = {"GOOD_QUALITY_CODES": [192]}
    if historical:
        cfg["ZMR_HISTORICAL"] = historical
    monkeypatch.setenv("APP_CONFIG", json.dumps(cfg))
    orig = fake._fetch_measurements

    async def with_products(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df["PRODUCT_ID"] = [products[i] for i in range(len(df))]
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", with_products)


HIST = {"A": {"target": 50, "sigma": 2}, "B": {"target": 80, "sigma": 4}}
FROZEN = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"UCL": 3.0, "LCL": -3.0, "SIGMA_METHOD": "zmr_historical", "N_POINTS": 20}


def series(c_params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=c_params or Q)


def test_series_z_mr_and_products(monkeypatch):
    setup(monkeypatch, [53.0, 76.0, 57.0, 30.0], ["A", "B", "A", "C"], HIST, [FROZEN])
    d = series().json()["data"]
    p = d["points"]
    assert [x["product_id"] for x in p] == ["A", "B", "A", "C"]
    assert_close(p[0]["z"], 1.5, 1e-9)
    assert_close(p[1]["z"], -1.0, 1e-9)
    assert_close(p[1]["mr_z"], 2.5, 1e-9) and p[0]["mr_z"] is None
    assert p[0]["target"] == 50.0 and p[0]["sigma_p"] == 2.0 and p[1]["target"] == 80.0
    assert_close(p[2]["z"], 3.5, 1e-9)
    assert [s["rule_code"] for s in p[2]["signals"]] == ["beyond_limit"] and p[0]["signals"] == [] and p[1]["signals"] == []
    assert p[3]["z"] is None and p[3]["evaluated"] is False and p[3]["z_reason_code"] == "NO_BASELINE" and p[3]["signals"] == []
    assert d["products_missing_baseline"] == ["C"]
    by = {x["product_id"]: x for x in d["products"]}
    assert by["A"]["sigma_source"] == "historical" and by["A"]["target"] == 50.0 and by["C"]["sigma_source"] is None
    lim = d["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["is_trial"] is False


def test_baseline_estimates_when_no_historical(monkeypatch):
    rng = np.random.default_rng(7)
    a, b = list(50 + rng.normal(0, 2, 10)), list(80 + rng.normal(0, 4, 10))
    setup(monkeypatch, a + b + [53.0, 76.0], ["A"] * 10 + ["B"] * 10 + ["A", "B"])
    d = series().json()["data"]
    est_a = product_estimates(a, ["A"] * 10)["A"]
    p = d["points"]
    assert_close(p[20]["target"], est_a.target, 1e-9)
    assert_close(p[20]["z"], (53.0 - est_a.target) / est_a.sigma, 1e-9)
    assert d["limits"][0]["is_trial"] is True and d["products_missing_baseline"] == []
    assert {x["sigma_source"] for x in d["products"]} == {"by_product"}


def test_sigma_zero_product_is_null_z_zero_variance(monkeypatch):
    setup(monkeypatch, [10.0, 53.0], ["Z", "A"], {**HIST, "Z": {"target": 10, "sigma": 0}}, [FROZEN])
    p = series().json()["data"]["points"]
    assert p[0]["z"] is None and p[0]["z_reason_code"] == "ZERO_VARIANCE" and p[0]["evaluated"] is False
    assert_close(p[1]["z"], 1.5, 1e-9)


def test_freeze(monkeypatch):
    rng = np.random.default_rng(7)
    a, b = list(50 + rng.normal(0, 2, 10)), list(80 + rng.normal(0, 4, 10))
    setup(monkeypatch, a + b, ["A"] * 10 + ["B"] * 10)
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert (d["cl"], d["ucl"], d["lcl"], d["sigma"]) == (0.0, 3.0, -3.0, 1.0)
    assert d["sigma_method"] == "zmr_by_product" and d["n_points"] == 20
    setup(monkeypatch, a + b, ["A"] * 10 + ["B"] * 10, HIST)
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["data"]["sigma_method"] == "zmr_historical"
    setup(monkeypatch, a[:4] + b[:3], ["A"] * 4 + ["B"] * 3)                  # no product has 5 baseline readings
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (4, 5)


def test_mr_panel(monkeypatch):
    setup(monkeypatch, [53.0, 76.0, 60.0, 30.0], ["A", "B", "B", "C"], HIST, [FROZEN])
    d = series({**Q, "panel": "spread"}).json()["data"]
    assert d["panel"] == "spread" and d["chart_type"] == "ZMR"
    assert [round(p["value"], 9) for p in d["points"]] == [2.5, 4.0]                          # Z 1.5, -1, -5; the C point is skipped
    assert [len(p["signals"]) for p in d["points"]] == [0, 1] and d["in_control"] is False  # 4.0 > 3.686
    lim = d["limits"][0]
    assert_close(lim["cl"], 1.1283791670955126, 1e-9)
    assert_close(lim["ucl"], 3.686, 1e-3)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True
    setup(monkeypatch, [53.0, 60.0], ["A", "B"], HIST, [FROZEN])                # Z 1.5 then -5.0: MR 6.5 > 3.686
    d = series({**Q, "panel": "spread"}).json()["data"]
    assert_close(d["points"][0]["value"], 6.5, 1e-9) and d["in_control"] is False
    assert [s["rule_code"] for s in d["points"][0]["signals"]] == ["beyond_limit"]
    assert series({**Q, "panel": "within"}).status_code == 400


def test_signals_route(monkeypatch):
    setup(monkeypatch, [53.0, 57.0], ["A", "A"], HIST, [FROZEN])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d["signals"]] == [(1001, "beyond_limit", "high")]
