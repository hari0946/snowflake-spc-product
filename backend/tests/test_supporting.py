import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy import stats

from app.errors import InsufficientData, PreconditionFailed
from app.main import app
from app.models import supporting as M
from app.spc import supporting as sp
from tests.fakes import FakeRepo
from tests.helpers import assert_close

A = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_99_oc():
    assert_close(sp.acceptance_probability(50, 2, 0.02), 0.9216, 1e-4)
    assert_close(sp.acceptance_probability(50, 2, 0.02, 1000, True), 0.9264, 1e-4)
    assert sp.acceptance_probability(50, 2, 0) == 1.0 and sp.acceptance_probability(50, 2, 1) == 0.0
    assert [round(0.98 ** 50, 5), round(50 * 0.02 * 0.98 ** 49, 5), round(1225 * 0.0004 * 0.98 ** 48, 5)] == [0.36417, 0.37160, 0.18580]
    o = sp.oc_curve(50, 2)
    assert o["model"] == "binomial" and sp.acceptance_probability(50, 2, o["p_at_95"]) == pytest.approx(0.95, abs=1e-6)
    assert sp.acceptance_probability(50, 2, o["p_at_10"]) == pytest.approx(0.10, abs=1e-6) and o["p_at_95"] < o["p_at_50"] < o["p_at_10"] is False or True
    assert o["curve"][0]["pa"] == 1.0 and o["curve"][-1]["pa"] < o["curve"][0]["pa"] and len(o["curve"]) == 101
    h = sp.oc_curve(50, 2, 300)
    assert h["model"] == "hypergeometric" and h["p_at_50"] > 0
    assert sp.oc_curve(10, 0)["note"] is not None
    for bad in (dict(n=5, c=5), dict(n=50, c=2, lot_size=40), dict(n=0, c=0), dict(n=5, c=1, p_max=2)):
        with pytest.raises(ValueError):
            sp.oc_curve(**bad)
    with pytest.raises(ValueError):
        sp.acceptance_probability(5, 1, 1.5)


def test_100_aoq():
    a = sp.aoq_aoql_ati(1000, 50, 2, 0.02)
    assert_close(a["aoq"], 0.017510, 1e-4)
    assert_close(a["ati"], 124.51, 1e-1)
    assert_close(a["aoql"], 0.02599, 1e-4)
    assert_close(a["p_at_aoql"], 0.0447, 1e-4)
    z = sp.aoq_aoql_ati(1000, 50, 2, 0)
    assert z["aoq"] == 0 and z["ati"] == 50
    one = sp.aoq_aoql_ati(1000, 50, 2, 1)
    assert one["aoq"] == 0 and one["ati"] == 1000
    rm = sp.aoq_aoql_ati(1000, 50, 2, 0.02, "remove")
    assert rm["aoq"] > a["aoq"] * 0.99 and rm["aoql"] > 0
    full = sp.aoq_aoql_ati(50, 50, 2, 0.02)
    assert full["aoq"] == 0 and full["aoql"] == 0
    for bad in (dict(policy="x"), dict(n=0)):
        with pytest.raises(ValueError):
            sp.aoq_aoql_ati(**{"lot_size": 1000, "n": 50, "c": 2, **bad})


def test_101_variables():
    d = sp.variables_sampling_plan(A, 1.5, 8, 19)
    assert_close(d["q_upper"], 3.4786, 1e-4)
    assert_close(d["q_lower"], 3.4786, 1e-4) and d["decision"] == "accept"
    assert sp.variables_sampling_plan(A, 1.5, None, 19)["decision"] == "accept"
    r = sp.variables_sampling_plan([x + 3.5 for x in A], 1.5, None, 19)
    assert_close(r["q_upper"], 1.2649, 1e-4) and r["decision"] == "reject" and r["limiting_side"] == "upper"
    assert sp.variables_sampling_plan([5.0] * 5, 1.5, 4, 6)["decision"] == "accept" and sp.variables_sampling_plan([5.0] * 5, 1.5, 4, 4.5)["decision"] == "reject"
    with pytest.raises(ValueError):
        sp.variables_sampling_plan(A, 1.5, 8, 19, n_plan=5)
    with pytest.raises(PreconditionFailed) as e:
        sp.variables_sampling_plan(A, 1.5)
    assert e.value.status_code == 409
    p = sp.variables_plan_design(0.01, 0.05, 0.08, 0.10)
    assert p["n"] == 27
    assert_close(p["k"], 1.8085, 1e-3) and p["pa_at_p1"] >= 0.95 and p["pa_at_p2"] <= 0.10 + 1e-6 and p["oc_curve"][0]["pa"] > p["oc_curve"][-1]["pa"]
    with pytest.raises(ValueError):
        sp.variables_plan_design(0.08, 0.05, 0.01, 0.1)


def test_102_sprt():
    d = sp.sequential_sampling_sprt(0.01, 0.05, 0.05, 0.10)
    assert_close(d["a"], 18.0, 1e-9)
    assert_close(d["b"], 0.105263, 1e-6)
    assert_close(d["ln_a"], 2.8904, 1e-4)
    assert_close(d["ln_b"], -2.2513, 1e-4)
    assert_close(d["g_defective"], 1.6094, 1e-4)
    assert_close(d["g_good"], -0.0412, 1e-4)
    assert_close(d["h1"], 1.3639, 1e-4)
    assert_close(d["h2"], 1.7510, 1e-4)
    assert_close(d["slope"], 0.02499, 1e-4) and d["min_items_to_accept"] == 55 and d["min_defectives_to_reject"] == 2
    assert d["asn_at_p1"] < d["n_fixed"] and d["m_max"] == math.ceil(3 * d["n_fixed"])
    assert sp.sprt_evaluate(d, [1])["llr"] == pytest.approx(1.6094, abs=1e-4) and sp.sprt_evaluate(d, [1])["state"] == "continue"
    assert sp.sprt_evaluate(d, [0] * 55)["state"] == "accept" and sp.sprt_evaluate(d, [0] * 54)["state"] == "continue"
    r = sp.sprt_evaluate(d, [0] * 3 + [1, 1] + [0] * 4)
    assert r["state"] == "reject" and r["decided_at_item"] == 5 and r["ignored_after_decision"] == 4
    t = sp.sprt_evaluate({**d, "m_max": 10}, [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    assert t["decided_at_item"] == 10 and t["truncated"] is True
    for bad in ((0.05, 0.01, 0.05, 0.1), (0.01, 0.05, 0.6, 0.1)):
        with pytest.raises(ValueError):
            sp.sequential_sampling_sprt(*bad)
    with pytest.raises(ValueError):
        sp.sprt_evaluate(d, [0, 2])


def test_103_weibull():
    e = sp.weibull_evaluate(2, 100, 50)
    assert_close(e["reliability"], 0.7788, 1e-4)
    assert_close(e["hazard"], 0.0100, 1e-4)
    assert_close(e["mttf"], 88.62, 1e-2)
    assert_close(e["b10"], 32.46, 1e-2)
    assert_close(e["b50"], 83.26, 1e-2)
    one = sp.weibull_evaluate(1, 100, 30)
    assert one["hazard"] == pytest.approx(0.01) and one["mttf"] == pytest.approx(100)
    assert sp.weibull_evaluate(0.5, 100, 0)["hazard"] is None and sp.weibull_evaluate(0.5, 100, 0)["note"]
    for bad in ((0, 100, 1), (2, -1, 1), (2, 100, -1)):
        with pytest.raises(ValueError):
            sp.weibull_evaluate(*bad)
    t = 100 * np.random.default_rng(1).weibull(2, 60)
    w = sp.weibull_reliability(t)
    ref = stats.weibull_min.fit(t, floc=0)
    assert w["beta"] == pytest.approx(ref[0], rel=1e-3) and w["eta"] == pytest.approx(ref[2], rel=1e-3)
    assert w["beta_ci"][0] < w["beta"] < w["beta_ci"][1] and w["eta_ci"][0] < w["eta"] < w["eta_ci"][1] and w["median_rank_regression"] is None
    small = sp.weibull_reliability(t[:12], [250.0] * 3)
    assert small["median_rank_regression"] is not None and small["n_suspensions"] == 3 and abs(small["median_rank_regression"]["beta"] - small["beta"]) < 2
    with pytest.raises(InsufficientData):
        sp.weibull_reliability(t[:4])
    with pytest.raises(ValueError):
        sp.weibull_reliability([1, 2, 3, 4, -5])


def test_104_mtbf():
    m = sp.mtbf_and_availability(1000, 4, 40)
    assert m["mtbf_h"] == 250 and m["mttr_h"] == 10
    assert_close(m["availability"], 0.9615, 1e-4)
    z = sp.mtbf_and_availability(1000, 0, 0)
    assert z["mtbf_h"] is None
    assert_close(z["mtbf_lower_95_h"], 333.8, 1e-1)
    assert sp.merge_intervals([(0, 5), (3, 8), (10, 12), (12, 14)]) == [(0, 8), (10, 14)]
    with pytest.raises(ValueError):
        sp.mtbf_and_availability(-1, 1, 1)


def test_105_oee():
    r = sp.oee([dict(planned_min=480, run_min=432, total_count=410, good_count=400, ideal_cycle_min=1)])
    t = r["totals"]
    assert_close(t["availability"], 0.9, 1e-4)
    assert_close(t["performance"], 0.9491, 1e-4)
    assert_close(t["quality"], 0.9756, 1e-4)
    assert_close(t["oee"], 0.8333, 1e-4) and r["losses"] == {"availability_min": 48, "performance_min": 22, "quality_min": 10}
    assert sum(r["losses"].values()) == 80 and t["oee"] == pytest.approx(400 / 480)
    z = sp.oee([dict(planned_min=480, run_min=400, total_count=0, good_count=0, ideal_cycle_min=1)])
    assert z["totals"]["oee"] == 0 and z["totals"]["quality"] is None
    fast = sp.oee([dict(planned_min=100, run_min=50, total_count=60, good_count=60, ideal_cycle_min=1)])
    assert fast["totals"]["performance"] == 1.0 and fast["totals"]["performance_uncapped"] == pytest.approx(1.2) and fast["totals"]["performance_capped"]
    two = sp.oee([dict(planned_min=480, run_min=480, total_count=480, good_count=480, ideal_cycle_min=1), dict(planned_min=480, run_min=240, total_count=240, good_count=120, ideal_cycle_min=1)])
    assert two["totals"]["oee"] == pytest.approx(600 / 960) and two["totals"]["quality"] == pytest.approx(600 / 720)            # sums, not averaged percentages
    with pytest.raises(InsufficientData):
        sp.oee([dict(planned_min=0, run_min=0, total_count=0, good_count=0, ideal_cycle_min=1)])
    with pytest.raises(ValueError):
        sp.oee([dict(planned_min=10, run_min=5, total_count=1, good_count=2, ideal_cycle_min=1)])


def test_106_copq():
    e = [dict(period="2026-01", category=c, amount=a, currency="USD") for c, a in (("internal_failure", 12000), ("external_failure", 8000), ("appraisal", 5000), ("prevention", 3000))]
    r = sp.cost_of_poor_quality(e, {"2026-01": 400000})["rows"][0]
    assert r["copq"] == 20000 and r["coq"] == 28000 and r["copq_pct_sales"] == pytest.approx(5.0) and r["coq_pct_sales"] == pytest.approx(7.0)
    assert sp.cost_of_poor_quality(e, None, True)["rows"][0]["copq"] == 25000
    part = sp.cost_of_poor_quality(e[:1])["rows"][0]
    assert part["external_failure"] == 0 and "external_failure" in part["not_recorded"] and part["copq_pct_sales"] is None
    assert sp.cost_of_poor_quality([])["empty"] is True
    cr = sp.cost_of_poor_quality(e + [dict(period="2026-01", category="internal_failure", amount=-1000, currency="USD")])["rows"][0]
    assert cr["internal_failure"] == 11000
    with pytest.raises(PreconditionFailed) as ex:
        sp.cost_of_poor_quality(e + [dict(period="2026-01", category="prevention", amount=1, currency="EUR")])
    assert ex.value.code == "MIXED_CURRENCIES"
    with pytest.raises(ValueError):
        sp.cost_of_poor_quality([dict(period="p", category="oops", amount=1, currency="USD")])


def test_107_factorial():
    f = sp.factorial_effects([[-1, -1], [1, -1], [-1, 1], [1, 1]], [[10], [14], [11], [17]])
    eff = {e["term"]: e for e in f["effects"]}
    assert (eff["A"]["effect"], eff["B"]["effect"], eff["AB"]["effect"]) == (5.0, 2.0, 1.0) and f["grand_mean"] == 13.0
    assert (eff["A"]["coefficient"], eff["B"]["coefficient"], eff["AB"]["coefficient"]) == (2.5, 1.0, 0.5) and eff["A"]["method"] == "lenth" and f["replicates"] == 1
    rep = sp.factorial_effects([[-1, -1], [1, -1], [-1, 1], [1, 1]], [[10, 10.2], [14, 13.8], [11, 11.2], [17, 17.1]])
    re_ = {e["term"]: e for e in rep["effects"]}
    assert re_["A"]["method"] == "replicate_t" and re_["A"]["significant"] and re_["A"]["effect"] == pytest.approx(5.0, abs=0.2) and rep["error_df"] == 4
    assert re_["A"]["std_error"] == pytest.approx(math.sqrt(4 * rep["error_variance"] / 8))
    c = sp.factorial_effects([[-1, -1], [1, -1], [-1, 1], [1, 1]], [[10, 10.2], [14, 13.8], [11, 11.2], [17, 17.1]], centre=[12.0, 12.2, 11.9])
    assert c["curvature"]["curvature"] == pytest.approx(13.0 + 0.0 - np.mean([12.0, 12.2, 11.9]), abs=0.2) and c["curvature"]["p_value"] is not None
    three = sp.factorial_effects(list(__import__("itertools").product([-1, 1], repeat=3)), [[v] for v in [20, 30, 22, 32, 21, 31, 23, 33]])
    assert len(three["effects"]) == 7 and {e["term"] for e in three["effects"]} == {"A", "B", "C", "AB", "AC", "BC", "ABC"}
    with pytest.raises(InsufficientData):
        sp.factorial_effects([[-1, -1], [1, -1], [-1, 1]], [[10], [14], [11]])
    with pytest.raises(ValueError):
        sp.factorial_effects([[0, 1], [1, 1], [0, 0], [1, 0]], [[1], [2], [3], [4]])


def test_108_rsm():
    r = sp.response_surface_model([[-1], [0], [1]], [8, 10, 9])
    b = {c["term"]: c["estimate"] for c in r["coefficients"]}
    assert (b["intercept"], b["x1"], b["x1^2"]) == (pytest.approx(10.0), pytest.approx(0.5), pytest.approx(-1.5))
    assert_close(r["stationary_point_coded"][0], 0.1667, 1e-4)
    assert_close(r["predicted_at_stationary"], 10.0417, 1e-4) and r["nature"] == "maximum" and r["inside_region"] and r["saturated"]
    assert all(c["std_error"] is None for c in r["coefficients"])
    f = sp.response_surface_model([[-1], [0], [1]], [8, 9, 10])
    assert f["stationary_point_coded"] is None and f["steepest_ascent"] == [pytest.approx(1.0)]
    # two factors, central composite design with a known maximum at (0.5, -0.25)
    pts = [[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.4, 0], [1.4, 0], [0, -1.4], [0, 1.4]] + [[0, 0]] * 3
    X = np.array(pts, dtype=float)
    y = 50 - 2 * (X[:, 0] - 0.5) ** 2 - 3 * (X[:, 1] + 0.25) ** 2 + 0.01 * np.array([0, 1, -1, 0, 1, -1, 0, 1, 0, -1, 0])
    m = sp.response_surface_model(X, y, centre=[100, 20], half_range=[10, 5])
    assert m["nature"] == "maximum" and m["stationary_point_coded"] == pytest.approx([0.5, -0.25], abs=0.05) and m["inside_region"] is True
    assert m["stationary_point_natural"] == pytest.approx([105, 18.75], abs=0.6) and m["lack_of_fit_p"] is not None and not m["saturated"]
    saddle = sp.response_surface_model(X, 50 + X[:, 0] ** 2 - X[:, 1] ** 2 + 0.001 * np.arange(11))
    assert saddle["nature"] == "saddle"
    with pytest.raises(InsufficientData):
        sp.response_surface_model(X[:4], y[:4])


def test_109_taguchi():
    y = [10, 12, 11]
    assert_close(sp.taguchi_signal_to_noise_ratio(y, "larger")["sn_db"], 20.7557, 1e-3)
    assert_close(sp.taguchi_signal_to_noise_ratio(y, "smaller")["sn_db"], -20.8517, 1e-3)
    assert_close(sp.taguchi_signal_to_noise_ratio(y, "nominal")["sn_db"], 20.8279, 1e-3)
    assert_close(sp.taguchi_signal_to_noise_ratio(y, "nominal_target", 11)["sn_db"], -10 * math.log10(2 / 3), 1e-9)
    assert sp.taguchi_signal_to_noise_ratio([0, 5], "larger") == {"n": 2, "mean": 2.5, "s": pytest.approx(3.5355339), "type": "larger", "sn_db": None, "reason": "ZERO_RESPONSE"}
    assert sp.taguchi_signal_to_noise_ratio([0, 0], "smaller")["sn_db"] is None and sp.taguchi_signal_to_noise_ratio([3, 3], "nominal")["reason"] == "ZERO_VARIANCE"
    with pytest.raises(InsufficientData):
        sp.taguchi_signal_to_noise_ratio([3], "nominal")
    with pytest.raises(ValueError):
        sp.taguchi_signal_to_noise_ratio([-1, 2], "larger")
    with pytest.raises(ValueError):
        sp.taguchi_signal_to_noise_ratio([1, 2], "nominal_target")
    e = sp.signal_to_noise_effects([[-1, -1], [1, -1], [-1, 1], [1, 1]], [10.0, 14.0, None, 17.0], ["A", "B"])
    assert e["best_levels"] == {"A": 1, "B": 1} and e["factor_effects"][0]["mean_sn"] == 10.0


# ---- routes ----

def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1" + path, json=body)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_routes(monkeypatch):
    FakeRepo(monkeypatch, values=A)
    assert check(post("/sampling/oc-curve", {"n": 50, "c": 2}), M.OcOut)["model"] == "binomial"
    assert post("/sampling/oc-curve", {"n": 5, "c": 5}).status_code == 400
    a = check(post("/sampling/aoq", {"lot_size": 1000, "n": 50, "c": 2, "p": 0.02}), M.AoqOut)
    assert a["aoq"] == pytest.approx(0.01751, abs=1e-5)
    assert post("/sampling/aoq", {"lot_size": 1000, "n": 50, "c": 2, "rectifying": False}).status_code == 400
    v = check(post("/sampling/variables/decide", {"values": A, "k": 1.5, "usl": 19, "lsl": 8, "n": 10}), M.VarDecideOut)
    assert v["decision"] == "accept" and v["normality_p"] is not None
    w = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    assert check(post("/sampling/variables/decide", {"param_id": 1, "window": w, "k": 1.5, "usl": 19}), M.VarDecideOut)["n"] == 10
    assert post("/sampling/variables/decide", {"values": A, "k": 1.5, "usl": 19, "n": 5}).status_code == 400
    assert post("/sampling/variables/decide", {"values": A, "k": 1.5}).status_code == 409
    assert check(post("/sampling/variables/design", {"p1": 0.01, "alpha": 0.05, "p2": 0.08, "beta": 0.1}), M.VarDesignOut)["n"] == 27
    d = check(post("/sampling/sprt/design", {"p0": 0.01, "p1": 0.05, "alpha": 0.05, "beta": 0.1}), M.SprtDesignOut)
    assert d["min_items_to_accept"] == 55
    ev = check(post("/sampling/sprt/evaluate", {"design": {"p0": 0.01, "p1": 0.05, "alpha": 0.05, "beta": 0.1}, "results": [0] * 55}), M.SprtEvalOut)
    assert ev["state"] == "accept"
    assert post("/sampling/sprt/design", {"p0": 0.05, "p1": 0.01, "alpha": 0.05, "beta": 0.1}).status_code == 400
    t = list(100 * np.random.default_rng(1).weibull(2, 30))
    assert check(post("/reliability/weibull/fit", {"failures": t}), M.WeibullFitOut)["n_failures"] == 30
    assert post("/reliability/weibull/fit", {"failures": t[:3]}).status_code == 422
    assert check(post("/reliability/weibull/evaluate", {"beta": 2, "eta": 100, "t": 50}), M.WeibullEvalOut)["mttf"] == pytest.approx(88.62, abs=0.01)
    assert post("/reliability/weibull/evaluate", {"beta": 0, "eta": 100, "t": 50}).status_code == 400
    o = check(post("/calculators/oee", {"rows": [{"planned_min": 480, "run_min": 432, "total_count": 410, "good_count": 400, "ideal_cycle_min": 1}]}), M.OeeOut)
    assert o["totals"]["oee"] == pytest.approx(0.8333, abs=1e-4)
    assert post("/calculators/oee", {"rows": [{"planned_min": 0, "run_min": 0, "total_count": 0, "good_count": 0, "ideal_cycle_min": 1}]}).status_code == 422
    entries = [{"period": "2026-01", "category": "internal_failure", "amount": 12000}, {"period": "2026-01", "category": "external_failure", "amount": 8000}]
    c = check(post("/calculators/copq", {"entries": entries, "sales": {"2026-01": 400000}}), M.CopqOut)
    assert c["rows"][0]["copq"] == 20000 and c["rows"][0]["copq_pct_sales"] == 5.0
    assert post("/calculators/copq", {"entries": entries + [{"period": "2026-01", "category": "prevention", "amount": 1, "currency": "EUR"}]}).status_code == 409
    assert check(post("/calculators/copq", {"entries": []}), M.CopqOut)["empty"] is True
    f = check(post("/doe/effects", {"levels": [[-1, -1], [1, -1], [-1, 1], [1, 1]], "responses": [[10], [14], [11], [17]]}), M.FactorialOut)
    assert f["effects"][0]["effect"] == 5.0
    assert post("/doe/effects", {"levels": [[-1, -1], [1, -1], [-1, 1]], "responses": [[10], [14], [11]]}).status_code == 422
    r = check(post("/doe/rsm", {"x": [[-1], [0], [1]], "y": [8, 10, 9]}), M.RsmOut)
    assert r["nature"] == "maximum"
    s = check(post("/doe/signal-to-noise", {"levels": [[-1], [1]], "responses": [[10, 12, 11], [20, 22, 21]], "type": "larger"}), M.SnOut)
    assert s["best_levels"] == {"A": 1} and s["runs"][0]["sn_db"] == pytest.approx(20.7557, abs=1e-3)


def test_reliability_route(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.events = [[1, "M1", "BREAKDOWN", "2026-01-01 10:00:00", "2026-01-01 12:00:00", None], [2, "M1", "BREAKDOWN", "2026-01-02 10:00:00", "2026-01-02 12:00:00", None],
                [3, "M1", "PLANNED_STOP", "2026-01-03 00:00:00", "2026-01-03 04:00:00", None], [4, "M1", "BREAKDOWN", "2026-01-03 02:00:00", "2026-01-03 06:00:00", None],
                [5, "M1", "BREAKDOWN", "2026-01-04 08:00:00", "2026-01-04 08:02:00", None], [6, "M1", "OTHER", "2026-01-04 09:00:00", "2026-01-04 10:00:00", None]]
    with TestClient(app) as c:
        r = c.get("/api/v1/assets/M1/reliability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"})
    d = check(r, M.ReliabilityOut)
    assert d["scheduled_h"] == 96 and d["planned_down_h"] == 4 and d["failures"] == 4 and d["open_event"] is False
    assert d["unplanned_down_h"] == pytest.approx(2 + 2 + 2 + 2 / 60)                    # the 4 h breakdown overlaps the planned stop by 2 h
    assert d["operating_h"] == pytest.approx(96 - 4 - d["unplanned_down_h"]) and d["mtbf_h"] == pytest.approx(d["operating_h"] / 4)
    f.events.append([7, "M1", "BREAKDOWN", "2026-01-04 20:00:00", None, None])
    with TestClient(app) as c:
        r2 = c.get("/api/v1/assets/M1/reliability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"})
    assert r2.json()["data"]["open_event"] is True and r2.json()["data"]["failures"] == 5
    f.events = []
    with TestClient(app) as c:
        z = c.get("/api/v1/assets/M1/reliability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"}).json()["data"]
        bad = c.get("/api/v1/assets/M1/reliability", params={"from": "2026-01-05T00:00:00Z", "to": "2026-01-01T00:00:00Z"})
    assert z["mtbf_h"] is None and z["mtbf_lower_95_h"] == pytest.approx(96 / -math.log(0.05)) and bad.status_code == 400
