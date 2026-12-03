import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import app
from app.models import capability as M
from tests.fakes import FakeRepo, inspections_frame

Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
X = np.random.default_rng(3).normal(13.5, 1.8, 60).round(2)


def setup(monkeypatch, values=X, **spec):
    f = FakeRepo(monkeypatch, values=list(values))
    f.parameter_overrides = {"LSL": 8.0, "USL": 19.0, "TARGET": 13.0, **spec}
    return f


def get(path, params=None, base="/api/v1/parameters/1"):
    with TestClient(app) as c:
        return c.get(base + path, params={**Q, **(params or {})})


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_capability_core(monkeypatch):
    setup(monkeypatch)
    d = check(get("/capability"), M.CapabilityOut)
    s, mean = X.std(ddof=1), X.mean()
    assert d["n"] == 60 and d["sigma_within_method"] == "mr" and d["sigma_overall"] == pytest.approx(s)
    assert d["pp"] == pytest.approx(11 / (6 * s)) and d["ppk"] == pytest.approx(min(19 - mean, mean - 8) / (3 * s))
    assert d["cp"] == pytest.approx(11 / (6 * d["sigma_within"])) and d["cpk"] <= d["cp"] and d["cpk_side"] in ("upper", "lower")
    assert d["cpk"] == pytest.approx(d["cp"] * (1 - d["k"]))
    assert d["cp_lower"] < d["cp"] < d["cp_upper"] and d["cpk_lower"] < d["cpk"] < d["cpk_upper"]
    assert d["cr"] == pytest.approx(1 / d["cp"]) and d["pr"] == pytest.approx(1 / d["pp"])
    assert d["cpm"] is not None and d["cpmk"] is not None and d["cpm_sigma_kind"] == "overall" and d["target_is_midpoint"] is False
    assert d["observed"]["n"] == 60 and d["expected"]["ppm_total_overall"] > 0 and d["gates"]["n_ok"] is True
    assert d["sigma_level_basis"] == "long_term" and d["sigma_level"] == pytest.approx(d["z_bench_overall"] + 1.5)
    assert d["z_shift_actual"] == pytest.approx(d["z_bench_within"] - d["z_bench_overall"])
    assert 0 < d["yield_expected_overall_pct"] <= 100 and d["yield_observed_pct"] == pytest.approx(100 * (1 - ((X < 8) | (X > 19)).sum() / 60))
    w = check(get("/capability", {"cpm_sigma": "within", "interval": "lower", "confidence": 0.9}), M.CapabilityOut)
    assert w["cpm_sigma_kind"] == "within" and w["cp_upper"] is None and w["interval_type"] == "lower"
    sub = check(get("/capability", {"subgroup_size": 5}), M.CapabilityOut)
    assert sub["sigma_within_method"] == "rbar"


def test_capability_edges(monkeypatch):
    setup(monkeypatch, USL=None)
    d = check(get("/capability"), M.CapabilityOut)
    assert d["cp"] is None and d["cpu"] is None and d["cpk_side"] == "lower" and "ONE_SIDED_SPEC" in d["reason_codes"] and d["pp"] is None
    setup(monkeypatch, LSL=None, USL=None)
    assert get("/capability").status_code == 409
    setup(monkeypatch, TARGET=None)
    d = check(get("/capability"), M.CapabilityOut)
    assert d["cpm"] is None and d["cpm_target_reason"] == "TARGET_REQUIRED"
    setup(monkeypatch, X[:10])
    assert get("/capability").status_code == 422
    setup(monkeypatch, [5.0] * 40)
    d = check(get("/capability"), M.CapabilityOut)
    assert "ZERO_VARIANCE" in d["reason_codes"] and d["cp"] is None and d["pp"] is None and d["cpk"] is None
    setup(monkeypatch, USL=7.0)
    assert get("/capability").status_code == 409                                  # USL below LSL: INVALID_SPEC_LIMITS
    setup(monkeypatch, TARGET=30.0)
    assert get("/capability").status_code == 400                                  # target outside the specification
    setup(monkeypatch, X + 20)
    d = check(get("/capability"), M.CapabilityOut)
    assert d["cpk"] < 0 and "MEAN_OUTSIDE_SPECIFICATION" in d["warnings"] and d["k"] > 1


def test_capability_transform_and_nonnormal(monkeypatch):
    y = np.exp(np.random.default_rng(4).normal(2.5, 0.3, 120))
    setup(monkeypatch, y, LSL=3.0, USL=40.0, TARGET=None)
    d = check(get("/capability", {"transform": "boxcox"}), M.CapabilityOut)
    assert d["transform"] == "boxcox" and d["lsl_t"] < d["usl_t"]
    n = check(get("/capability/non-normal"), M.NonNormalCapOut)
    assert n["method"] == "fitted" and n["pp"] > 0 and n["distribution"] is not None
    assert get("/capability/non-normal", {"method": "empirical"}).status_code == 422
    b = check(_post("/transform/box-cox/fit"), M.BoxCoxOut)
    assert b["lambda_hat"] == pytest.approx(0.0, abs=1.0) and b["lsl_t"] < b["usl_t"]
    setup(monkeypatch, list(X) + [0.0], LSL=3.0)
    assert _post("/transform/box-cox/fit").status_code == 422
    j = check(_post("/transform/johnson/fit"), M.JohnsonOut)
    assert j["family"] in ("SU", "SL", "SB")


def _post(path):
    with TestClient(app) as c:
        return c.post("/api/v1/parameters/1" + path, params=Q)


def test_attribute_dpmo_taguchi_calculators(monkeypatch):
    f = setup(monkeypatch)
    f.inspections = inspections_frame([5, 6, 4, 5, 7], [100] * 5, defects=[3, 4, 2, 5, 6])
    f.inspections["OPPORTUNITIES"] = 4
    f.inspections["UNITS"] = 100
    a = check(get("/capability/attribute", {"model": "binomial"}), M.AttrCapOut)
    assert a["p_bar"] == pytest.approx(27 / 500) and a["gates"]["stability_ok"] is True and a["z"] > 0
    p = check(get("/capability/attribute", {"model": "poisson"}), M.AttrCapOut)
    assert p["dpu"] == pytest.approx(20 / 500) and p["yield_poisson"] == pytest.approx(np.exp(-0.04))
    dm = check(get("/dpmo", {"param_id": 1}, base="/api/v1/quality"), M.DpmoOut)
    assert dm["rows"][0]["dpo"] == pytest.approx(20 / 2000) and dm["rows"][0]["dpmo"] == pytest.approx(10000)
    f.inspections["OPPORTUNITIES"] = None
    assert check(get("/dpmo", {"param_id": 1}, base="/api/v1/quality"), M.DpmoOut)["rows"][0]["reason_code"] == "OPPORTUNITIES_REQUIRED"
    t = check(get("/taguchi-loss", {"cost_at_lsl": 50, "cost_at_usl": 50}), M.LossOut)
    assert t["k_low"] == pytest.approx(50 / 25) and t["k_high"] == pytest.approx(50 / 36) and t["avg_loss_per_unit"] > 0
    assert t["loss_from_offset"] + t["loss_from_variance"] == pytest.approx(t["avg_loss_per_unit"])
    assert get("/taguchi-loss").status_code == 409
    with TestClient(app) as c:
        z = c.post("/api/v1/calculators/z-shift", json={"z_st": 4.5}).json()["data"]
        assert z["z_lt"] == pytest.approx(3.0) and z["ppm_lt"] == pytest.approx(1349.9, abs=0.1)
        assert c.post("/api/v1/calculators/z-shift", json={"z_st": 4.5, "shift": 3}).status_code == 400
        k = c.post("/api/v1/calculators/taguchi-loss", json={"y": 11.5, "target": 10, "limit": 12, "cost_at_limit": 50}).json()["data"]
        assert k["k"] == pytest.approx(12.5) and k["loss"] == pytest.approx(28.125)
        assert c.post("/api/v1/calculators/taguchi-loss", json={"y": 1, "target": 10, "limit": 10, "cost_at_limit": 5}).status_code == 400
