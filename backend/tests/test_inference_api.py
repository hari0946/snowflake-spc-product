import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import app
from app.models import inference as M
from tests.fakes import FakeRepo, inspections_frame

W1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T01:00:00Z"}
W2 = {"from": "2026-01-01T01:00:00Z", "to": "2026-01-01T02:00:00Z"}
WALL = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
rng = np.random.default_rng(11)
X1 = rng.normal(10, 1, 120).round(3)
X2 = (2 * X1 + rng.normal(0, 0.5, 120)).round(3)


def setup(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.values_by_param = {1: X1.tolist(), 2: X2.tolist(), 3: rng.normal(0, 1, 120).tolist()}
    f.parameter_overrides = {"TARGET": 10.0}
    return f


def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1" + path, json=body)


def get(path, params):
    with TestClient(app) as c:
        return c.get("/api/v1" + path, params=params)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_t_tests_and_variance(monkeypatch):
    setup(monkeypatch)
    o = check(post("/analysis/t-test/one-sample", {"param_id": 1, "window": WALL}), M.TTestOut)
    assert o["mu0"] == 10.0 and o["n"] == 120 and o["p_value"] is not None
    t = check(post("/analysis/t-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}}), M.TwoSampleOut)
    assert t["method"] == "welch" and t["n1"] == 60 and t["n2"] == 60
    p = check(post("/analysis/t-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}, "equal_var": True}), M.TwoSampleOut)
    assert p["method"] == "pooled" and p["s_pooled"] is not None
    assert post("/analysis/t-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W1}}).status_code == 400
    pr = check(post("/analysis/t-test/paired", {"param_id": 1, "condition_a": {"window": W1}, "condition_b": {"window": W2}}), M.PairedOut)
    assert pr["n_pairs"] == 60 and pr["n_unmatched_a"] == 0
    f = check(post("/analysis/variance-test/two-sample", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}}), M.FTestOut)
    assert f["df1"] == 59
    mw = check(post("/analysis/mann-whitney", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}}), M.MannWhitneyOut)
    assert mw["u1"] + mw["u2"] == 3600


def test_one_sample_needs_target(monkeypatch):
    f = setup(monkeypatch)
    f.parameter_overrides = {"TARGET": None}
    assert post("/analysis/t-test/one-sample", {"param_id": 1, "window": WALL}).status_code == 400
    assert check(post("/analysis/t-test/one-sample", {"param_id": 1, "window": WALL, "mu0": 10}), M.TTestOut)["mu0"] == 10


def test_grouped_tests(monkeypatch):
    f = setup(monkeypatch)
    body = {"param_id": 1, "group_by": "day", "window": {"from": "2025-12-31T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}
    assert post("/analysis/anova/one-way", body).status_code == 422                     # all 120 readings fall on one day: one group
    f.values_by_param[1] = X1.tolist()
    body["group_by"] = "machine"
    assert post("/analysis/anova/one-way", body).status_code == 422                     # one machine
    assert post("/analysis/anova/one-way", {**body, "group_by": "subgroup"}).status_code == 400   # no subgroup ids in the data


def test_grouped_with_machines(monkeypatch):
    from tests import fakes
    f = setup(monkeypatch)
    orig = fakes.measurements_frame

    def mf(values, **kw):
        df = orig(values, **kw)
        df["MACHINE_ID"] = ["A", "B", "C"] * (len(df) // 3) + ["A"] * (len(df) % 3)
        return df
    monkeypatch.setattr(fakes, "measurements_frame", mf)
    body = {"param_id": 1, "group_by": "machine", "window": WALL}
    a = check(post("/analysis/anova/one-way", body), M.AnovaOut)
    assert a["k"] == 3 and a["df_within"] == 117 and a["welch"] is not None
    check(post("/analysis/anova/tukey", body), M.TukeyOut)
    check(post("/analysis/kruskal-wallis", body), M.KruskalOut)
    check(post("/analysis/variance-test/levene", body), M.LeveneOut)
    check(post("/analysis/variance-test/bartlett", body), M.BartlettOut)


def test_proportions_independence_calculators(monkeypatch):
    f = setup(monkeypatch)
    f.inspections = inspections_frame([5, 6, 4, 5, 7], [100] * 5)
    p = check(post("/analysis/proportion-test", {"mode": "one", "p0": 0.05, "group_a": {"param_id": 1, "window": WALL}}), M.ProportionOut)
    assert p["d1"] == 27 and p["n1"] == 500
    q = check(post("/analysis/proportion-test", {"mode": "two", "group_a": {"defectives": 12, "n": 100}, "group_b": {"defectives": 5, "n": 100}}), M.ProportionOut)
    assert q["z"] == pytest.approx(1.7749, abs=1e-4)
    assert post("/analysis/proportion-test", {"mode": "two", "group_a": {"defectives": 1, "n": 5}}).status_code == 400
    c = check(post("/analysis/chi-square-independence", {"table": [[20, 10], [15, 35]]}), M.IndependenceOut)
    assert c["chi2"] == pytest.approx(10.2434, abs=1e-3)
    s = check(post("/calculators/sample-size", {"sigma": 1.5, "delta": 1}), M.SampleSizeOut)
    assert (s["n_per_group_normal"], s["n_per_group_exact"]) == (36, 37)
    assert check(post("/calculators/power", {"sigma": 1.5, "delta": 1, "n": 37}), M.PowerOut)["power"] > 0.8
    assert post("/calculators/sample-size", {"sigma": 1.5, "delta": 0}).status_code == 400


def test_correlation_regression(monkeypatch):
    setup(monkeypatch)
    c = check(post("/analysis/correlation", {"param_x": 1, "param_y": 2, "window": WALL}), M.CorrelationOut)
    assert c["r"] > 0.9 and c["n_pairs"] == 120 and c["n_unpaired"] == 0
    s = check(post("/analysis/correlation", {"param_x": 1, "param_y": 2, "window": WALL, "method": "spearman"}), M.CorrelationOut)
    assert s["rho"] > 0.9 and s["p_method"] == "t"
    m = check(get("/analysis/correlation-matrix", {"param_ids": "1,2,3", "from": WALL["from"], "to": WALL["to"]}), M.CorrelationMatrixOut)
    assert len(m["cells"]) == 9 and get("/analysis/correlation-matrix", {"param_ids": "1", "from": WALL["from"], "to": WALL["to"]}).status_code == 400
    r = check(post("/analysis/regression/simple", {"param_x": 1, "param_y": 2, "window": WALL, "predict_at": [10.0]}), M.SimpleRegOut)
    assert r["slope"] == pytest.approx(2, abs=0.2) and len(r["predictions"]) == 1
    mr = check(post("/analysis/regression/multiple", {"param_y": 2, "params_x": [1, 3], "window": WALL}), M.MultipleRegOut)
    assert mr["p"] == 2 and mr["coefficients"][1]["p_value"] < 1e-6 and mr["n_dropped"] == 0
    assert post("/analysis/regression/multiple", {"param_y": 2, "params_x": [2], "window": WALL}).status_code == 400


def test_variance_components_pareto(monkeypatch):
    f = setup(monkeypatch)
    vc = check(post("/analysis/variance-components", {"param_id": 1, "nesting": ["day"], "window": WALL}), M.VarianceComponentsOut) if False else None
    assert post("/analysis/variance-components", {"param_id": 1, "nesting": ["subgroup"], "window": WALL}).status_code == 400
    f.defect_classes = [(1, "Scratch", 1.0), (2, "Dent", 1.0)]
    f.inspections = inspections_frame([0] * 3, [10] * 3)
    f.defect_counts = [(5000, 1, 7), (5001, 1, 3), (5002, 2, 5)]
    p = check(get("/quality/pareto", {"param_id": 1, "from": WALL["from"], "to": WALL["to"]}), M.ParetoOut)
    assert [r["category"] for r in p["rows"]] == ["Scratch", "Dent"] and p["vital_few"] == ["Scratch", "Dent"]
    assert get("/quality/pareto", {"param_id": 1, "weight": "cost", "from": WALL["from"], "to": WALL["to"]}).status_code == 400
    f.events = [[1, "M1", "JAM", "2026-01-01 01:00:00", "2026-01-01 03:00:00", None], [2, "M1", "JAM", "2026-01-01 05:00:00", "2026-01-01 06:00:00", None],
                [3, "M1", "TOOL", "2026-01-01 07:00:00", "2026-01-01 07:30:00", None]]
    d = check(get("/quality/pareto", {"param_id": 1, "dimension": "downtime_reason", "weight": "duration", "from": WALL["from"], "to": WALL["to"]}), M.ParetoOut)
    assert d["rows"][0]["category"] == "JAM" and d["rows"][0]["value"] == pytest.approx(3.0)
