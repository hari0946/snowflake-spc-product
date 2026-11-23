import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import app
from app.models import distribution as M
from tests.fakes import FakeRepo

Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
X = np.random.default_rng(3).normal(13.5, 1.8, 120).round(2)
WIN = {"from": Q["from"], "to": Q["to"]}


def setup(monkeypatch, values=X, **spec):
    f = FakeRepo(monkeypatch, values=list(values))
    f.parameter_overrides = {"LSL": 8.0, "USL": 19.0, "TARGET": 13.0, **spec}
    return f


def call(method, path, params=None, json=None):
    with TestClient(app) as c:
        return c.request(method, "/api/v1" + path, params=params, json=json)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_histogram_boxplot(monkeypatch):
    setup(monkeypatch, RESOLUTION=0.01)
    d = check(call("GET", "/parameters/1/histogram", Q), M.HistogramOut)
    assert d["n"] == 120 and sum(b["count"] for b in d["bins"]) == 120 and d["curve"] is not None and d["bins"][0]["expected_overall"] is not None
    assert d["lsl"] == 8 and d["sigma_overall"] == pytest.approx(X.std(ddof=1))
    m = check(call("GET", "/parameters/1/histogram", {**Q, "bins": "6"}), M.HistogramOut)
    assert m["method"] == "manual" and len(m["bins"]) == 6
    assert call("GET", "/parameters/1/histogram", {**Q, "bins": "x"}).status_code in (400, 422)
    b = check(call("GET", "/parameters/1/boxplot", Q), M.BoxplotOut)
    assert b["groups"][0]["key"] == "all" and b["groups"][0]["n"] == 120
    assert check(call("GET", "/parameters/1/boxplot", {**Q, "group_by": "machine"}), M.BoxplotOut)["groups"][0]["key"] == "M1"
    assert call("GET", "/parameters/1/boxplot", {**Q, "group_by": "shift"}).status_code == 400


def test_normality_and_plots(monkeypatch):
    setup(monkeypatch)
    n = check(call("GET", "/parameters/1/normality", Q), M.NormalityOut)
    assert {t["name"] for t in n["tests"]} == {"shapiro_wilk", "anderson_darling", "dagostino_k2", "jarque_bera", "lilliefors", "ryan_joiner"}
    assert n["overall"]["normality_ok"] is True and "anderson_darling" in n["overall"]["rule"]
    s = check(call("GET", "/parameters/1/normality", {**Q, "tests": "shapiro"}), M.NormalityOut)
    assert len(s["tests"]) == 1 and s["overall"]["normality_ok"] is not None
    assert call("GET", "/parameters/1/normality", {**Q, "tests": "bogus"}).status_code == 400
    p = check(call("GET", "/parameters/1/probability-plot", Q), M.ProbPlotOut)
    assert p["r"] > 0.99 and p["plotting_position"] == "filliben"
    f = check(call("POST", "/parameters/1/distribution-fit", Q), M.DistFitOut)
    assert f["selected"] is not None and any(c["dist"] == "uniform" and not c["eligible"] for c in f["candidates"])


def test_outliers_and_independence(monkeypatch):
    y = list(X) + [40.0]
    setup(monkeypatch, y)
    z = check(call("GET", "/parameters/1/outliers/modified-z", Q), M.ModZOut)
    assert z["n_flagged"] >= 1 and any(p["value"] == 40.0 and p["flagged"] for p in z["points"])
    assert call("GET", "/parameters/1/outliers/modified-z", {**Q, "threshold": 2}).status_code in (400, 422)
    g = check(call("POST", "/analysis/outliers/grubbs", json={"param_id": 1, "window": WIN}), M.GrubbsOut)
    assert g["is_outlier"] and g["suspect"]["value"] == 40.0
    d = check(call("POST", "/analysis/outliers/dixon", json={"values": [10, 11, 11, 12, 12, 12, 13, 15, 20]}), M.DixonOut)
    assert d["ratio_type"] == "r11" and d["is_outlier"]
    assert call("POST", "/analysis/outliers/dixon", json={"values": [1, 2]}).status_code == 400
    assert call("POST", "/analysis/outliers/dixon", json={}).status_code == 400
    a = check(call("GET", "/parameters/1/autocorrelation", Q), M.AcfOut)
    assert a["ljung_box"] is not None and len(a["lags"]) == 20
    lb = check(call("GET", "/parameters/1/independence-test", {**Q, "lags": 5}), M.LjungBoxOut)
    assert lb["h"] == 5 and lb["df"] == 5
    assert call("GET", "/parameters/1/independence-test", {**Q, "lags": 0}).status_code == 400
    r = check(call("GET", "/parameters/1/runs-test", Q), M.RunsOut)
    assert r["valid"] and r["p_method"] in ("exact", "normal")
    t = check(call("GET", "/parameters/1/trend-test", Q), M.TrendOut)
    assert t["direction"] in ("rising", "falling", "none") and t["sen_slope_per_day"] is not None
    setup(monkeypatch, X[:9])
    assert call("GET", "/parameters/1/autocorrelation", Q).status_code == 422


def test_ks_and_chi_square(monkeypatch):
    setup(monkeypatch)
    k = check(call("POST", "/analysis/ks", json={"param_id": 1, "window": WIN, "distribution": "normal", "params": [13.5, 1.8]}), M.KsOut)
    assert k["valid"] and k["p_value"] is not None
    e = check(call("POST", "/analysis/ks", json={"param_id": 1, "window": WIN, "params": [13.5, 1.8], "params_source": "estimated_from_same_data"}), M.KsOut)
    assert e["p_value"] is None and "Lilliefors" in e["note"]
    assert call("POST", "/analysis/ks", json={"param_id": 1, "window": WIN, "params": [13.5, 0]}).status_code == 400
    c = check(call("POST", "/analysis/chi-square-gof", json={"observed": [8, 12, 20, 6, 4], "expected": [6, 14, 18, 8, 4]}), M.ChiSquareOut)
    assert c["df"] == 4 and c["p_value"] == pytest.approx(0.7953, abs=1e-4)
    assert call("POST", "/analysis/chi-square-gof", json={"observed": [1, 2], "expected": [0, 3]}).status_code == 400
    assert call("POST", "/analysis/chi-square-gof", json={"observed": [5, 5], "expected": [5, 5], "n_estimated_params": 1}).status_code == 422
