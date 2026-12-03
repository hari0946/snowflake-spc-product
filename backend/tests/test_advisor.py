import itertools
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.main import app
from app.spc import advisor
from app.spc.advisor import AdviceRule, advise, build_data_profile, validate_rules
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close


def var_frame(values, keys=None):
    n = len(values)
    return pd.DataFrame({
        "VALUE": np.asarray(values, dtype="float64"),
        "MEASURED_AT": pd.date_range("2026-01-01", periods=n, freq="min"),
        "SUBGROUP_KEY": keys if keys is not None else [None] * n,
        "MACHINE_ID": "M1", "PRODUCT_ID": None,
    })


def brute_mk(x):
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i, j in itertools.combinations(range(n), 2))
    _, t = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18
    z = 0 if s == 0 else (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var)
    return s, 2 * stats.norm.sf(abs(z))


# ---- statistics ----

@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, np.random.default_rng(3).normal(size=40)])
def test_mann_kendall_matches_brute_force(x):
    s, _, p = advisor.mann_kendall(x)
    bs, bp = brute_mk(x)
    assert s == bs
    assert_close(p, bp, 1e-12)


def test_mann_kendall_known_direction_and_degenerate():
    s, z, p = advisor.mann_kendall(SAMPLE_C)       # strictly increasing, no ties: S = n(n-1)/2
    assert s == 45 and z > 0 and p < 0.001
    assert advisor.mann_kendall(np.full(5, 2.0)) is None


def test_lag1_autocorr_formula():
    x = np.random.default_rng(1).normal(size=50)
    d = x - x.mean()
    assert_close(advisor.lag1_autocorr(x), (d[:-1] * d[1:]).sum() / (d * d).sum(), 1e-12)
    assert advisor.lag1_autocorr(np.full(40, 3.0)) is None


def test_skewness_formula_sample_e():
    d = SAMPLE_E - SAMPLE_E.mean()
    m2, m3 = (d**2).mean(), (d**3).mean()
    assert_close(advisor.skewness(SAMPLE_E), m3 / m2**1.5, 1e-12)


def test_normality_uses_shapiro_and_is_deterministic_above_cap():
    assert_close(advisor.normality_p(SAMPLE_A), stats.shapiro(SAMPLE_A).pvalue, 1e-12)
    big = np.random.default_rng(5).normal(size=7000)
    assert advisor.normality_p(big) == advisor.normality_p(big)
    assert advisor.normality_p(np.full(10, 1.0)) is None


# ---- profile ----

def test_profile_variable_sample_b_subgroups():
    keys = [f"g{i // 5}" for i in range(20)]
    p = build_data_profile(var_frame(SAMPLE_B, keys), intent="prioritise")
    assert (p["data_kind"], p["n_points"], p["intent"]) == ("variable", 20, "prioritise")
    assert (p["n_min"], p["n_max"], p["n_mode"], p["equal_n"], p["n_streams"]) == (5, 5, 5, True, 1)
    assert p["lag1_autocorr"] is None and p["lag1_autocorr_reason_code"] == "N_TOO_SMALL"   # 20 < 30
    assert p["expected_count_per_sample"] is None
    assert p["expected_count_per_sample_reason_code"] == "NOT_APPLICABLE_FOR_VARIABLE_DATA"
    assert_close(p["skewness"], stats.skew(SAMPLE_B, bias=True), 1e-12)


def test_profile_unequal_subgroups_mode_is_smallest_most_frequent():
    keys = ["a"] * 2 + ["b"] * 2 + ["c"] * 3 + ["d"] * 3 + ["e"] * 4
    p = build_data_profile(var_frame(np.arange(14.0), keys))
    assert (p["n_min"], p["n_max"], p["n_mode"], p["equal_n"]) == (2, 4, 2, False)


def test_profile_without_subgroup_keys_and_streams():
    f = var_frame(SAMPLE_A)
    f.loc[5:, "MACHINE_ID"] = "M2"
    p = build_data_profile(f)
    assert (p["n_min"], p["n_max"], p["n_mode"], p["equal_n"]) == (None, None, None, None)
    assert p["n_streams"] == 2


def test_profile_autocorr_from_30_points_and_small_n_codes():
    x = np.random.default_rng(2).normal(size=30)
    p = build_data_profile(var_frame(x))
    d = x - x.mean()
    assert_close(p["lag1_autocorr"], (d[:-1] * d[1:]).sum() / (d * d).sum(), 1e-12)
    assert p["lag1_autocorr_reason_code"] is None
    p2 = build_data_profile(var_frame([1.0, 2.0]))
    for name in ("mann_kendall_p", "normality_p", "skewness"):
        assert p2[name] is None and p2[name + "_reason_code"] == "N_TOO_SMALL"
    p3 = build_data_profile(var_frame(np.full(6, 4.0)))
    assert p3["skewness_reason_code"] == "ZERO_VARIANCE" and p3["mann_kendall_p_reason_code"] == "ZERO_VARIANCE"


def test_profile_attribute():
    df = pd.DataFrame({"INSPECTED_AT": pd.date_range("2026-01-01", periods=4, freq="h"),
                       "SAMPLE_SIZE": [50, 50, 100, 100], "DEFECTIVES": [1, 2, 3, 4]})
    p = build_data_profile(df)
    assert (p["data_kind"], p["n_points"], p["n_min"], p["n_max"], p["n_mode"], p["equal_n"]) == \
        ("attribute", 4, 50, 100, 50, False)
    assert_close(p["expected_count_per_sample"], 75.0 * 10 / 300)
    assert p["n_streams"] is None and p["skewness"] is None
    assert p["skewness_reason_code"] == "NOT_DEFINED_FOR_ATTRIBUTE_DATA"
    zero = build_data_profile(df.assign(SAMPLE_SIZE=0))
    assert zero["expected_count_per_sample"] is None and zero["expected_count_per_sample_reason_code"] == "NO_SAMPLES"


def test_profile_rejects_unknown_frame():
    with pytest.raises(ValueError):
        build_data_profile(pd.DataFrame({"X": [1]}))


# ---- advice rules ----

def rule(rule_id, priority, pred, types=("A", "B"), pre=()):
    return AdviceRule(rule_id, priority, pred, tuple(types), f"reason {rule_id}", tuple(pre))


def test_registry_is_valid_and_advice_is_empty_without_rows():
    validate_rules(advisor.ADVICE_RULES)
    out = advise({"data_kind": "variable", "n_mode": 5, "n_points": 5}, [])
    assert out == {"recommendations": [], "warnings": [], "rules_version": advisor.ADVICE_RULES_VERSION}


def test_advise_orders_by_priority_and_builds_alternatives_and_warnings():
    rules = [
        rule("R2", 20, lambda p: True),
        rule("R1", 10, lambda p: p["n_points"] > 3, pre=[("enough", lambda p: (p["n_points"] > 100, "need > 100 points")),
                                                          ("ok", lambda p: (True, "fine"))]),
        rule("R3", 5, lambda p: False),
    ]
    out = advise({"data_kind": "variable", "n_mode": 9, "n_points": 9}, rules)
    assert [r["rule_id"] for r in out["recommendations"]] == ["R1", "R2"]
    r1 = out["recommendations"][0]
    assert r1["chart_types"] == ["A", "B"] and r1["alternatives"] == ["B"] and r1["reason"] == "reason R1"
    assert r1["preconditions"] == [{"name": "enough", "passed": False, "detail": "need > 100 points"},
                                   {"name": "ok", "passed": True, "detail": "fine"}]
    assert out["warnings"] == ["R1: precondition enough failed: need > 100 points"]


def test_validate_rules_rejects_bad_rows():
    with pytest.raises(ValueError):
        validate_rules([rule("X", 1, lambda p: True), rule("X", 2, lambda p: True)])
    with pytest.raises(ValueError):
        validate_rules([AdviceRule("X", 1, lambda p: True, (), "r")])


# ---- route ----

BODY = {"subject": {"param_id": 1}, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"},
        "intent": "prioritise"}


def test_recommend_variable_route(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    monkeypatch.setattr(advisor, "ADVICE_RULES", [rule("R1", 1, lambda p: p["data_kind"] == "variable" and p["intent"] == "prioritise")])
    with TestClient(app) as c:
        r = c.post("/api/v1/chart-advisor/recommend", json=BODY)
    assert r.status_code == 200, r.text
    d, meta = r.json()["data"], r.json()["meta"]
    assert d["profile"]["n_points"] == 10 and d["profile"]["data_kind"] == "variable" and d["profile"]["intent"] == "prioritise"
    assert [x["rule_id"] for x in d["recommendations"]] == ["R1"] and d["warnings"] == ["autocorrelation not assessed: fewer than 30 points"] and d["rules_version"] == "v1"
    assert meta["n_used"] == 10


def test_recommend_attribute_route(monkeypatch):
    fake = FakeRepo(monkeypatch)
    fake.inspections = pd.DataFrame({"INSPECTION_ID": [1, 2], "PARAM_ID": 1,
                                     "INSPECTED_AT": pd.date_range("2026-01-01", periods=2, freq="h"),
                                     "SAMPLE_SIZE": [50, 50], "DEFECTIVES": [1, 3], "DEFECTS": [1, 3],
                                     "OPPORTUNITIES": [1, 1], "UNITS": None})
    body = {**BODY, "subject": {"param_id": 1, "kind": "attribute"}}
    with TestClient(app) as c:
        d = c.post("/api/v1/chart-advisor/recommend", json=body).json()["data"]
    assert d["profile"]["data_kind"] == "attribute" and d["profile"]["expected_count_per_sample"] == 2.0
    assert [x["rule_id"] for x in d["recommendations"]] == ["CS_MSA", "CS_C_CHART"]          # no gauge study yet, then the C chart (equal units)


def test_recommend_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.post("/api/v1/chart-advisor/recommend", json={**BODY, "subject": {"param_id": 9}}).status_code == 404
        swapped = {**BODY, "window": {"from": BODY["window"]["to"], "to": BODY["window"]["from"]}}
        assert c.post("/api/v1/chart-advisor/recommend", json=swapped).status_code == 400
        assert c.post("/api/v1/chart-advisor/recommend", json={**BODY, "intent": ""}).status_code == 400
        assert c.post("/api/v1/chart-advisor/recommend", json={**BODY, "subject": {"param_id": 1, "kind": "x"}}).status_code == 400


def test_recommend_window_too_large(monkeypatch):
    import json
    FakeRepo(monkeypatch, values=SAMPLE_A)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.post("/api/v1/chart-advisor/recommend", json=BODY)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE" and r.json()["max_rows"] == 3
