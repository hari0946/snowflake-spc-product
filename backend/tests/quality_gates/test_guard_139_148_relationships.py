"""Guardrails items 139-148: Mann-Whitney, proportions, chi-square, correlation, regression, power, variance components, Pareto. Names: test_g<item>_<k>."""
import inspect
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData
from app.main import app
from app.spc import inference as inf
from tests import fakes
from tests.fakes import FakeRepo, inspections_frame

RNG = np.random.default_rng(139)
W1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T01:00:00Z"}
W2 = {"from": "2026-01-01T01:00:00Z", "to": "2026-01-01T02:00:00Z"}
WALL = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
A = RNG.normal(10, 1, 60)
B = RNG.normal(10.5, 1, 60)
AB = list(A) + list(B)


def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1" + path, json=body)


def get(path, params):
    with TestClient(app) as c:
        return c.get("/api/v1" + path, params=params)


def setup(monkeypatch, values=(), by_param=None):
    f = FakeRepo(monkeypatch, values=list(values))
    if by_param:
        f.values_by_param = by_param
    f.parameter_overrides = {"TARGET": 10.0}
    return f


def mw(body=None):
    return post("/analysis/mann-whitney", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": W2}, **(body or {})})


# ---------------------------------------------------------------- 139 Mann-Whitney
def test_g139_1():
    r = inf.mann_whitney([2.0] * 5, [2.0] * 6)
    assert r["z"] is None and r["p_value"] is None and r["reject"] is None


def test_g139_2(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.mann_whitney([1, 2, 3], [1, 2, 3, 4])
    setup(monkeypatch, [1.0, 2.0, 3.0] + [1.0] * 0)
    w1 = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:03:00Z"}
    w2 = {"from": "2026-01-01T00:03:00Z", "to": "2026-01-01T00:10:00Z"}
    assert post("/analysis/mann-whitney", {"param_id": 1, "group_a": {"window": w1}, "group_b": {"window": w2}}).status_code == 422


def test_g139_3(monkeypatch):
    setup(monkeypatch, list(RNG.normal(10, 0.1, 60)) + list(RNG.normal(10.3, 3, 60)))
    d = mw().json()["data"]
    assert "stochastic ordering" in d["interpretation"] and "medians differ" not in d["interpretation"]
    assert "not about the medians" in d["interpretation"] or d["spreads"] == "similar"
    assert "median" not in inf.mann_whitney(A, B)["interpretation"].replace("not about the medians", "")


def test_g139_4(monkeypatch):
    setup(monkeypatch, AB)
    r = post("/analysis/mann-whitney", {"param_id": 1, "group_a": {"window": W1}, "group_b": {"window": WALL}})
    assert r.status_code == 400 and r.json()["code"] == "OVERLAPPING_GROUPS"


def test_g139_5(monkeypatch):
    setup(monkeypatch, [float("nan"), float("inf")] + list(A[:58]) + list(B))
    r = mw()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n1"] == 58
    with pytest.raises(ValueError):
        inf.mann_whitney([1, 2, float("nan"), 4], [1, 2, 3, 4])


# ---------------------------------------------------------------- 140 proportions
def prop(body):
    return post("/analysis/proportion-test", body)


def test_g140_1():
    for p0 in (0, 1, -0.2, 1.5):
        assert prop({"mode": "one", "p0": p0, "group_a": {"defectives": 2, "n": 50}}).status_code == 400
    assert prop({"mode": "one", "p0": 0.1, "group_a": {"defectives": 51, "n": 50}}).status_code == 400
    assert prop({"mode": "one", "p0": 0.1, "group_a": {"defectives": -1, "n": 50}}).status_code == 400
    assert prop({"mode": "one", "p0": 0.1, "group_a": {"defectives": 0, "n": 0}}).status_code == 422
    assert prop({"mode": "two", "group_a": {"defectives": 1, "n": 5}, "group_b": {"defectives": 0, "n": 0}}).status_code == 422


def test_g140_2():
    for d, n in ((0, 0), (30, 30)):
        r = inf.tests_for_proportions("two", d, 30, d, 30) if n else None
    r = inf.tests_for_proportions("two", 0, 30, 0, 40)
    assert r["z"] is None and r["p_value"] is None and "no defects" in r["note"]
    r = inf.tests_for_proportions("two", 30, 30, 40, 40)
    assert r["z"] is None and r["p_value"] is None


def test_g140_3(monkeypatch):
    f = setup(monkeypatch)
    f.inspections = inspections_frame([1, 20, 2, 25, 1, 30], [100] * 6)                  # scattered far beyond binomial
    d = prop({"mode": "one", "p0": 0.1, "group_a": {"param_id": 1, "window": WALL}}).json()["data"]
    assert d["dispersion_verdict"] == "overdispersed" and "OVERDISPERSED_SAMPLES_AGGREGATED" in d["warnings"]
    f.inspections = inspections_frame([10, 11, 9, 10, 10, 10], [100] * 6)
    d = prop({"mode": "one", "p0": 0.1, "group_a": {"param_id": 1, "window": WALL}}).json()["data"]
    assert "OVERDISPERSED_SAMPLES_AGGREGATED" not in d["warnings"]


def test_g140_4():
    assert prop({"mode": "one", "p0": 0.1, "group_a": {"defectives": 2.5, "n": 50}}).status_code == 400
    assert prop({"mode": "one", "p0": 0.1, "group_a": {"defectives": 2, "n": 50.5}}).status_code == 400
    with pytest.raises(BadArgument):
        inf.tests_for_proportions("one", 2.5, 50, p0=0.1)


def test_g140_5():
    big = prop({"mode": "one", "p0": 0.5, "group_a": {"defectives": 60, "n": 100}}).json()["data"]
    small = prop({"mode": "one", "p0": 0.05, "group_a": {"defectives": 2, "n": 30}}).json()["data"]
    assert big["method"] == "z" and small["method"] == "exact_binomial"


# ---------------------------------------------------------------- 141 chi-square independence
def chi(t, **kw):
    return post("/analysis/chi-square-independence", {"table": t, **kw})


def test_g141_1():
    d = chi([[20, 10, 0], [15, 35, 0]]).json()["data"]
    assert d["dropped"]["cols"] == [2] and d["c"] == 2
    d = chi([[20, 10], [0, 0], [15, 35]]).json()["data"]
    assert d["dropped"]["rows"] == [1]


def test_g141_2():
    d = chi([[3, 4], [5, 2]]).json()["data"]
    assert d["valid"] is False and d["min_expected"] < 5 and "Fisher" in d["note"] and "merg" in d["note"]
    r = inf.chi_square_test_of_independence([[2, 3], [4, 3]])
    assert r["valid"] is False and r["method"] == "fisher"


def test_g141_3():
    assert chi([[20, 10], [15, -5]]).status_code == 400
    assert chi([[20.5, 10], [15, 5]]).status_code == 400
    with pytest.raises(BadArgument):
        inf.chi_square_test_of_independence([[0.4, 0.6], [0.5, 0.5]])


def test_g141_4():
    d = chi([[20, 10], [15, 35]]).json()["data"]
    assert "same unit" in d["independence_note"]


def test_g141_5():
    ok = [[5] * 20 for _ in range(20)]
    assert chi(ok).status_code == 200
    assert chi([[5] * 21 for _ in range(20)]).status_code == 400
    assert chi([[5] * 20 for _ in range(21)]).status_code == 400


# ---------------------------------------------------------------- 142 Pearson
X1 = RNG.normal(10, 1, 60)
X2 = 2 * X1 + RNG.normal(0, 0.5, 60)


def corr(body=None):
    return post("/analysis/correlation", {"param_x": 1, "param_y": 2, "window": WALL, **(body or {})})


def test_g142_1(monkeypatch):
    r = inf.pearson_correlation([1.0] * 5, [1, 2, 3, 4, 5])
    assert r["valid"] is False and r["r"] is None and r["reason_code"] == "ZERO_VARIANCE"
    with pytest.raises(InsufficientData):
        inf.pearson_correlation([1, 2], [1, 2])
    setup(monkeypatch, by_param={1: [5.0] * 20, 2: list(X2[:20])})
    d = corr()
    assert d.status_code == 200 and d.json()["data"]["valid"] is False
    setup(monkeypatch, by_param={1: [1.0, 2.0], 2: [3.0, 5.0]})
    assert corr().status_code == 422


def test_g142_2():
    r = inf.pearson_correlation([1, 2, 3, 4], [2, 4, 6, 8])
    assert r["r"] == 1.0 and r["ci_lower"] == 1.0 and r["ci_upper"] == 1.0 and r["p_value"] == 0.0 and not any(math.isnan(v) for v in (r["r"], r["ci_lower"]))
    n = inf.pearson_correlation([1, 2, 3, 4], [8, 6, 4, 2])
    assert n["r"] == -1.0


def test_g142_3(monkeypatch):
    with pytest.raises(BadArgument):
        inf.pearson_correlation([1, 2, 3], [1, 2])
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2[:40])})
    d = corr().json()
    assert d["data"]["n_pairs"] == 40 and d["data"]["n_unpaired"] == 20                  # paired by timestamp, the rest reported unpaired


def test_g142_4(monkeypatch):
    t = np.arange(60) * 0.3
    setup(monkeypatch, by_param={1: list(t + RNG.normal(0, .1, 60)), 2: list(t * 2 + RNG.normal(0, .1, 60))})
    assert "AUTOCORRELATED_SERIES_SPURIOUS_CORRELATION_POSSIBLE" in corr().json()["data"]["warnings"]
    assert "AUTOCORRELATED_SERIES_SPURIOUS_CORRELATION_POSSIBLE" in corr({"pairing": "unit"}).json()["data"]["warnings"]


def test_g142_5(monkeypatch):
    x = list(RNG.normal(0, 1, 30)) + [30.0]
    y = list(RNG.normal(0, 1, 30)) + [30.0]
    r = inf.pearson_correlation(x, y)
    assert r["r"] > 0.9 and abs(r["spearman_rho"]) < 0.5 and r["high_leverage"] is True
    setup(monkeypatch, by_param={1: x, 2: y})
    d = corr().json()["data"]
    assert d["spearman_rho"] is not None and d["high_leverage"] is True


def test_g142_6(monkeypatch):
    setup(monkeypatch, by_param={1: [float("nan")] + list(X1[:59]), 2: [float("inf")] + list(X2[:59])})
    r = corr()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_pairs"] == 59
    with pytest.raises(ValueError):
        inf.pearson_correlation([1, 2, float("nan"), 4], [1, 2, 3, 4])


# ---------------------------------------------------------------- 143 Spearman
def test_g143_1(monkeypatch):
    r = inf.spearman_correlation([3.0] * 6, [1, 2, 3, 4, 5, 6])
    assert r["valid"] is False and r["rho"] is None
    with pytest.raises(InsufficientData):
        inf.spearman_correlation([1, 2, 3], [1, 2, 3])
    setup(monkeypatch, by_param={1: list(X1[:3]), 2: list(X2[:3])})
    assert corr({"method": "spearman"}).status_code == 422


def test_g143_2():
    r = inf.spearman_correlation(list(range(12)), [v * 2 for v in range(12)])
    assert r["rho"] == pytest.approx(1.0) and r["t"] is None and r["p_value"] == pytest.approx(2 / math.factorial(12)) and r["p_method"] == "exact"
    s = inf.spearman_correlation(list(range(6)), list(range(6)))
    assert s["p_method"] == "exact" and 0 < s["p_value"] < 0.01


def test_g143_3():
    r = inf.spearman_correlation([1, 2, 2, 3, 4, 5], [1, 3, 3, 2, 5, 4])
    ra, rb = __import__("scipy.stats").stats.rankdata([1, 2, 2, 3, 4, 5]), __import__("scipy.stats").stats.rankdata([1, 3, 3, 2, 5, 4])
    assert r["rho"] == pytest.approx(float(np.corrcoef(ra, rb)[0, 1])) and r["ties_x"] == 1 and r["ties_y"] == 1


def test_g143_4():
    with pytest.raises(BadArgument):
        inf.spearman_correlation([1, 2, 3, 4], [1, 2, 3])


def test_g143_5(monkeypatch):
    setup(monkeypatch, by_param={1: [float("nan")] + list(X1[:59]), 2: [float("inf")] + list(X2[:59])})
    r = corr({"method": "spearman"})
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_pairs"] == 59
    with pytest.raises(ValueError):
        inf.spearman_correlation([1, 2, float("inf"), 4], [1, 2, 3, 4])


# ---------------------------------------------------------------- 144 simple regression
def reg(body=None):
    return post("/analysis/regression/simple", {"param_x": 1, "param_y": 2, "window": WALL, **(body or {})})


def test_g144_1(monkeypatch):
    with pytest.raises(InsufficientData):
        inf.simple_regression([2.0, 2.0, 2.0], [1, 2, 3])
    two = inf.simple_regression([1.0, 3.0], [2.0, 8.0])
    assert two["slope"] == 3.0 and two["s_e"] is None and two["slope_se"] is None and two["slope_p"] is None
    setup(monkeypatch, by_param={1: [2.0] * 10, 2: list(X2[:10])})
    assert reg().status_code == 422
    setup(monkeypatch, by_param={1: [1.0, 3.0], 2: [2.0, 8.0]})
    d = reg()
    assert d.status_code == 200 and d.json()["data"]["s_e"] is None


def test_g144_2(monkeypatch):
    x = list(RNG.normal(0, 1, 30)) + [40.0]
    y = list(RNG.normal(0, 1, 31))
    r = inf.simple_regression(x, y)
    assert 30 in r["diagnostics"]["high_leverage_points"] and r["high_leverage"] is True
    setup(monkeypatch, by_param={1: x, 2: y})
    d = reg().json()["data"]
    assert 30 in d["diagnostics"]["high_leverage_points"]


def test_g144_3(monkeypatch):
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2)})
    assert reg().json()["data"]["diagnostics"]["durbin_watson"] is not None


def test_g144_4(monkeypatch):
    with pytest.raises(BadArgument):
        inf.simple_regression([1, 2, 3], [1, 2])
    setup(monkeypatch, by_param={1: [float("nan")] + list(X1[:59]), 2: [float("inf")] + list(X2[:59])})
    r = reg()
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 59


def test_g144_5(monkeypatch):
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2)})
    assert "attenuation" in reg().json()["data"]["attenuation_note"]


def test_g144_6(monkeypatch):
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2)})
    p = reg({"predict_at": [float(X1.mean()), float(X1.max()) + 50]}).json()["data"]["predictions"]
    assert p[0]["extrapolated"] is False and p[1]["extrapolated"] is True


# ---------------------------------------------------------------- 145 multiple regression
def mreg(body=None):
    return post("/analysis/regression/multiple", {"param_y": 2, "params_x": [1, 3], "window": WALL, **(body or {})})


def test_g145_1(monkeypatch):
    src = inspect.getsource(inf.multiple_regression)
    assert "np.linalg.inv(" not in src and "lstsq" in src
    x = np.column_stack([X1, X1 * 2])
    with pytest.raises(Exception) as e:
        inf.multiple_regression(x, X2, ["a", "b"])
    assert e.value.status_code == 409 and e.value.code == "COLLINEAR"
    r = inf.multiple_regression(np.column_stack([X1, RNG.normal(0, 1, 60)]), X2)
    assert r["coefficients"][1]["std_error"] > 0


def test_g145_2():
    with pytest.raises(InsufficientData):
        inf.multiple_regression(np.array([[1.0, 2], [2, 1], [3, 5]]), [1.0, 2.0, 4.0])


def test_g145_3(monkeypatch):
    setup(monkeypatch, by_param={1: [float("nan")] + list(X1[:59]), 2: list(X2[:60]), 3: list(RNG.normal(0, 1, 60))})
    d = mreg()
    assert d.status_code == 200 and d.json()["data"]["n_dropped"] >= 0 and d.json()["meta"]["n_null"] == 1 and d.json()["data"]["n"] == 59


def test_g145_4(monkeypatch):
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2), 3: list(RNG.normal(0, 1, 60))})
    assert "association" in mreg().json()["data"]["caption"]


def test_g145_5(monkeypatch):
    x1 = RNG.normal(0, 1, 60)
    x2 = x1 + RNG.normal(0, 0.01, 60)
    r = inf.multiple_regression(np.column_stack([x1, x2]), x1 + RNG.normal(0, 1, 60))
    assert r["collinearity_warning"] is True and max(c["vif"] for c in r["coefficients"][1:]) > 100
    strict = inf.multiple_regression(np.column_stack([x1, x2]), x1 + RNG.normal(0, 1, 60), vif_threshold=1e9)
    assert strict["collinearity_warning"] is False
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2), 3: list(RNG.normal(0, 1, 60))})
    assert mreg({"vif_threshold": 50}).json()["data"]["vif_threshold"] == 50
    assert mreg({"vif_threshold": 0.5}).status_code == 400


def test_g145_6(monkeypatch):
    setup(monkeypatch, by_param={1: list(X1), 2: list(X2)})
    assert mreg({"params_x": [99]}).status_code == 404
    assert mreg({"params_x": ["1 + 2"]}).status_code == 400
    assert mreg({"params_x": ["__import__('os')"]}).status_code == 400


# ---------------------------------------------------------------- 146 power
def test_g146_1():
    for body in ({"sigma": 1, "delta": 0}, {"sigma": 0, "delta": 1}, {"sigma": -1, "delta": 1}):
        assert post("/calculators/sample-size", body).status_code == 400
        assert post("/calculators/power", {**body, "n": 10}).status_code == 400


def test_g146_2():
    base = {"sigma": 1, "delta": 1}
    for extra in ({"power": 0.04}, {"power": 0.05}, {"power": 1}, {"power": 1.2}, {"alpha": 0}, {"alpha": 1}, {"alpha": -0.1}):
        assert post("/calculators/sample-size", {**base, **extra}).status_code == 400, extra
    assert post("/calculators/power", {**base, "alpha": 1.5, "n": 10}).status_code == 400


def test_g146_3():
    r = post("/calculators/sample-size", {"sigma": 10, "delta": 0.01}).json()["data"]
    assert r["n_per_group_normal"] > 100000 and "100 000" in r["note"] and math.isfinite(r["achieved_power"])
    ok = post("/calculators/sample-size", {"sigma": 1.5, "delta": 1}).json()["data"]
    assert ok["note"] is None


def test_g146_4():
    for bad in ("NaN", "Infinity", "-Infinity", '"x"'):
        raw = '{"sigma": %s, "delta": 1}' % bad
        raw2 = '{"sigma": 1, "delta": %s}' % bad
        with TestClient(app) as c:
            for body in (raw, raw2):
                assert c.post("/api/v1/calculators/sample-size", content=body, headers={"content-type": "application/json"}).status_code == 400
    with pytest.raises(BadArgument):
        inf.power_and_sample_size("two_sample", float("nan"), 1.0)
    with pytest.raises(BadArgument):
        inf.power_and_sample_size("two_sample", 1.0, float("inf"))


# ---------------------------------------------------------------- 147 variance components
def with_machines(monkeypatch, fn, days=False):
    orig = fakes.measurements_frame

    def mf(values, **kw):
        df = orig(values, **kw)
        df["MACHINE_ID"] = [fn(i) for i in range(len(df))]
        if days:
            df["MEASURED_AT"] = [pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 15, minutes=i % 15) for i in range(len(df))]
        return df
    monkeypatch.setattr(fakes, "measurements_frame", mf)


def vc(nesting):
    return post("/analysis/variance-components", {"param_id": 1, "nesting": nesting, "window": WALL})


def test_g147_1():
    r = inf.variance_components([[10.0, 10.1, 9.9, 10.0], [10.0, 9.9, 10.1, 10.0], [10.1, 10.0, 9.9, 10.0]])
    c = {x["source"]: x for x in r["components"]}
    assert c["between"]["variance"] == 0.0 and c["between"]["clamped_at_zero"] is True


def test_g147_2(monkeypatch):
    setup(monkeypatch, list(A))
    r = vc(["machine"])
    assert r.status_code == 422 and "machine" in r.json()["detail"] and "one level" in r.json()["detail"]


def test_g147_3(monkeypatch):
    setup(monkeypatch, list(A))
    with_machines(monkeypatch, lambda i: "AB"[i % 2], days=True)
    wide = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-10T00:00:00Z"}
    # day inside machine: the same day occurs under both machines -> crossed
    r2 = post("/analysis/variance-components", {"param_id": 1, "nesting": ["machine", "day"], "window": wide})
    assert r2.status_code == 400 and "gauge R&R" in r2.json()["detail"]


def test_g147_4(monkeypatch):
    r = inf.variance_components([list(A[:10]), list(A[10:25]), list(A[25:30])])
    assert r["balanced"] is False and r["method"] == "reml"
    with pytest.raises(InsufficientData):
        inf.variance_components([{"nested": [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0]]]}])


def test_g147_5(monkeypatch):
    setup(monkeypatch, list(A[:30]) + [float("nan"), float("inf")] + list(A[30:]))
    with_machines(monkeypatch, lambda i: "ABC"[i % 3])
    r = vc(["machine"])
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        inf.variance_components([[1, 2, float("nan")], [1, 2, 3]])


# ---------------------------------------------------------------- 148 Pareto
def pareto(f, **kw):
    return get("/quality/pareto", {"param_id": 1, "from": WALL["from"], "to": WALL["to"], **kw})


def test_g148_1(monkeypatch):
    f = setup(monkeypatch)
    f.defect_classes = [(1, "Scratch", 1.0)]
    f.defect_counts = []
    f.inspections = inspections_frame([0] * 3, [10] * 3)
    d = pareto(f).json()["data"]
    assert d["empty"] is True and d["message"] == "No defects recorded in this period" and d["rows"] == []
    assert inf.pareto_analysis({"a": 0, "b": 0})["empty"] is True


def test_g148_2():
    r = inf.pareto_analysis({"only": 7})
    assert len(r["rows"]) == 1 and r["rows"][0]["pct"] == 100.0 and r["rows"][0]["cum_pct"] == 100.0


def test_g148_3(monkeypatch):
    r = inf.pareto_analysis({f"c{i}": 5 for i in range(30)}, top=3)
    assert r["other_larger_than_top"] is True
    f = setup(monkeypatch)
    f.defect_classes = [(i, f"C{i}", 1.0) for i in range(1, 8)]
    f.defect_counts = [(5000 + i - 1, i, 5) for i in range(1, 8)]
    f.inspections = inspections_frame([0] * 7, [10] * 7)
    d = pareto(f, top=2).json()["data"]
    assert d["refine_categories"] is True and "refine" in d["suggestion"]


def test_g148_4(monkeypatch):
    with pytest.raises(ValueError):
        inf.pareto_analysis({"a": -1, "b": 3})
    f = setup(monkeypatch)
    f.defect_classes = [(1, "Scratch", 1.0)]
    f.defect_counts = [(5000, 1, -3)]
    f.inspections = inspections_frame([0] * 3, [10] * 3)
    assert pareto(f).status_code == 400
    f.defect_counts = [(5000, 1, 2.5)]
    assert pareto(f).status_code == 400


def test_g148_5(monkeypatch):
    f = setup(monkeypatch)
    evil = "x'; DROP TABLE CORE.FACT_MEASUREMENT; --" + "y" * 500
    f.defect_classes = [(1, evil, 1.0), (2, "Dent", 1.0)]
    f.defect_counts = [(5000, 1, 4), (5001, 2, 2)]
    f.inspections = inspections_frame([0] * 3, [10] * 3)
    d = pareto(f).json()["data"]
    assert len(d["rows"][0]["category"]) <= 100 and d["rows"][0]["category"].startswith("x'; DROP")
    assert "param_id" in inspect.signature(__import__("app.db.repo", fromlist=["x"]).fetch_defect_counts).parameters


def test_g148_6(monkeypatch):
    f = setup(monkeypatch)
    f.defect_classes = [(1, "Scratch", 1.0)]
    f.defect_counts = [(5000, 1, 4)]
    f.inspections = None
    d = pareto(f).json()["data"]
    assert d["volume_missing"] is True and d["per_unit_rates"] is None and "rates per unit" in d["volume_note"]
    f.inspections = inspections_frame([0] * 3, [10] * 3)
    d = pareto(f).json()["data"]
    assert d["volume_missing"] is False and d["per_unit_rates"]["Scratch"] == pytest.approx(4 / 30)
