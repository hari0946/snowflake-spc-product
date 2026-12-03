"""SPC logic sheet: the pure guard-rail decisions, against the sheet's constructed tests."""
import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from app.errors import InsufficientData, PreconditionFailed
from app.spc import supporting as S
from tests.helpers import assert_close

A = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
B = A + [11, 13, 12, 14, 10, 15, 14, 16, 13, 17]
C = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
E = [10, 11, 11, 12, 12, 12, 13, 15, 20]


def test_1_status():
    assert S.common_cause_and_special_cause(False, [{"status": "open"}])["status"] is None
    assert S.common_cause_and_special_cause(True, [])["status"] == "in_control"
    r = S.common_cause_and_special_cause(True, [{"status": None, "detected_at": datetime(2026, 1, 1)}, {"status": "closed", "detected_at": datetime(2026, 1, 2)}])
    assert r["status"] == "signal" and r["open_signals"] == 1 and r["last_signal_at"] == datetime(2026, 1, 2) and r["window_points"] == 25
    assert S.common_cause_and_special_cause(True, [{"status": "acknowledged"}, {"status": "in_action"}])["status"] == "in_control"


def test_2_rational_subgrouping():
    g = lambda m, t, sh=None: {"keys": {"machine": m, "product": ["a"] * len(m), "shift": sh or [1] * len(m), "operator": ["x"] * len(m)}, "times": t}
    r = S.rational_subgrouping({1: g([7, 7, 7, 8, 7], [0, 10, 20, 30, 40]), 2: g([7] * 5, [0, 10, 20, 30, 40]), 3: g([7] * 5, [0] * 5, [1, 1, 1, 2, 2]), 4: g([7], [0])}, max_span_s=100)
    assert r["n_subgroups"] == 3 and r["mixed"] == [{"subgroup_id": 1, "reasons": ["machine"]}, {"subgroup_id": 3, "reasons": ["shift"]}] and r["pct_mixed"] == pytest.approx(200 / 3)
    sp = S.rational_subgrouping({1: g([7] * 3, [0, 500, 900])}, max_span_s=100)
    assert sp["mixed"][0]["reasons"] == ["span"]
    op = {"keys": {"machine": [1, 1], "product": [1, 1], "shift": [1, 1], "operator": ["a", "b"]}, "times": [0, 1]}
    w = S.rational_subgrouping({1: op}, 100)
    assert w["n_mixed"] == 0 and w["warnings"] == {1: ["operator"]}
    nk = S.rational_subgrouping({1: {"keys": {"machine": [1, 1]}, "times": [0, 1]}}, 100)
    assert set(nk["unverifiable"]) == {"product", "shift", "operator"}


def test_3_spread_first():
    assert S.check_the_spread_chart_first(0)["interpretation_blocked"] is False
    b = S.check_the_spread_chart_first(1)
    assert b == {"spread_chart_in_control": False, "interpretation_blocked": True, "blocked_reason": "RANGE_OUT_OF_CONTROL"}
    assert S.check_the_spread_chart_first(0, 2)["blocked_reason"] == "SPREAD_OUT_OF_CONTROL_IN_BASELINE"
    assert S.centre_signals(True, [1, 2]) == [] and S.centre_signals(False, [1]) == [1]


def test_4_phase_i():
    p = S.phase_i_and_phase_ii(A + [30], [False] * 10 + [True])
    assert_close(p["passes"][0]["ucl"], 25.6347, 1e-3) and p["passes"][0]["flagged"] == [10]
    f = p["final"]
    assert (f["n"], round(f["cl"], 4), round(f["ucl"], 4), round(f["lcl"], 4)) == (10, 13.5, 20.2944, 6.7056) and p["stable"] and len(p["passes"]) == 2
    nc = S.phase_i_and_phase_ii(A + [30], [False] * 11)
    assert nc["unexplained"] == [10] and nc["stable"] is False and len(nc["passes"]) == 1
    assert S.limit_state(None) == "trial" and S.limit_state({"LOCKED_BY": "a", "VALID_TO": None}) == "frozen" and S.limit_state({"LOCKED_BY": "a", "VALID_TO": 1}) == "superseded"


def test_5_spec_limits():
    assert S.control_limits_are_not_specification_limits("XBAR_R", 8, 19, 13) == {"allows_spec_lines": False, "spec_lines": None}
    assert S.control_limits_are_not_specification_limits("I_MR", 8, 19, 13)["spec_lines"] == {"lsl": 8, "usl": 19, "target": 13}
    with pytest.raises(ValueError, match="LIMITS_EQUAL_SPEC"):
        S.check_manual_limits(8, 19, 8, 19)
    S.check_manual_limits(6.7056, 20.2944, 8, 19)
    lo, hi = S.natural_process_limits(13.5, 1.7197)
    assert_close(lo, 8.3409, 1e-4)
    assert_close(hi, 18.6591, 1e-4)


def test_6_stability_gate():
    assert S.in_control_is_not_the_same_as_capable(True, 0)["stability"] == "stable" and S.in_control_is_not_the_same_as_capable(True, 0)["capability_flag"] is None
    assert S.in_control_is_not_the_same_as_capable(False, 0)["stability"] == "unknown" and S.in_control_is_not_the_same_as_capable(None, 0)["capability_flag"] == "not_predictive"
    u = S.in_control_is_not_the_same_as_capable(True, 1)
    assert u["stability"] == "unstable" and u["stability_ok"] is False and S.in_control_is_not_the_same_as_capable(True, 0, False)["stability"] == "unstable"


def test_7_sigma_kinds():
    w, o = S.KindedSigma(1.7197, "within", "rbar"), S.KindedSigma(1.8496, "overall")
    assert_close(S.cp_index_requires_within(w, 8, 19), 1.0661, 1e-4)
    assert_close(S.pp_index_requires_overall(o, 8, 19), 0.9912, 1e-4)
    with pytest.raises(ValueError):
        S.cp_index_requires_within(o, 8, 19)
    with pytest.raises(ValueError):
        S.pp_index_requires_overall(w, 8, 19)
    r = S.short_term_and_long_term_variation(w, o, 1.0661, 0.9912)
    assert_close(r["overall_over_within"], 1.0755, 1e-4)
    assert_close(r["ppk_over_cpk"], 0.9298, 1e-4) and r["between_subgroup_movement"] is False
    assert S.short_term_and_long_term_variation(w, S.KindedSigma(3.0, "overall"))["between_subgroup_movement"] is True
    with pytest.raises(ValueError):
        S.short_term_and_long_term_variation(o, w)


def test_8_independence():
    r = S.independence_assumption(C)
    assert r["classification"] == "not_assessed" and r["r1"] is None
    s = S.independence_assumption(C, min_n=10)
    assert_close(s["r1"], 0.6940, 1e-4) and s["classification"] == "strong" and s["recommendation"] == "trend chart" and s["trend_detected"]
    assert S.independence_assumption(A)["classification"] == "not_assessed" and S.independence_assumption(A, min_n=10)["r1"] < 0
    rng = np.random.default_rng(3)
    assert S.independence_assumption(rng.normal(0, 1, 60))["classification"] in ("independent", "weak")
    ar = np.zeros(80)
    for i in range(1, 80):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    st = S.independence_assumption(ar - np.linspace(0, 0, 80))
    assert st["classification"] == "strong" and ("residual" in st["recommendation"] or st["recommendation"] == "trend chart")
    alt = S.independence_assumption([1.0, 2.0] * 20 + rng.normal(0, 0.01, 0).tolist())
    assert alt["r1"] < -0.9 and "NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS" in alt["warnings"]


def test_9_normality():
    r = S.normality_assumption(B)
    assert r["normality_ok"] is True
    assert_close(r["statistic"], 0.2533, 1e-3)
    assert_close(r["p_value"], 0.697, 1e-3) and r["test"] == "anderson_darling"
    e = S.normality_assumption(E)
    assert e["status"] == "not_assessed" and e["normality_ok"] is None and e["warnings"]
    assert_close(e["p_value"], 0.015, 5e-3)
    skew = S.normality_assumption(np.random.default_rng(1).exponential(1, 100))
    assert skew["normality_ok"] is False and skew["status"] == "rejected"


def test_10_zones():
    z = S.zones(13.5, 15.8073, 11.1927, [13, 14, 12, 15])
    assert {k: round(v, 4) for k, v in z["zones"].items()} == {"u1": 14.2691, "u2": 15.0382, "l1": 12.7309, "l2": 11.9618}
    assert [(p["zone"], p["side"]) for p in z["points"]] == [("C", "below"), ("C", "above"), ("B", "below"), ("B", "above")]
    assert S.zones(2.326, 4.9, 0.0, [1.0], lcl_is_clamped=True)["zones"]["l1"] is None
    e = S.zones(0, 3, -3, [3.0, 1.0, 2.0, 0.0, 5.0])["points"]
    assert [p["zone"] for p in e] == ["OUT", "B", "A", "C", "OUT"] and e[3]["side"] == "on"
    assert S.zones(0, 0, 0)["zones"] is None


def test_11_over_adjustment():
    pts = [f"2026-01-01T{h:02d}:00" for h in range(0, 24)]
    r = S.over_adjustment(["2026-01-01T05:00", "2026-01-01T10:00", "2026-01-01T15:00"], [], pts, A)
    assert (r["adjustments"], r["unwarranted"], r["unwarranted_rate"], r["verdict"]) == (3, 3, 1.0, "possible_tampering")
    w = S.over_adjustment(["2026-01-01T06:20"], ["2026-01-01T06:00"], pts, A)
    assert w["unwarranted"] == 0 and w["runs_test"] is None and w["verdict"] == "ok" and w["alternation_signals"] == 0
    zig = S.over_adjustment([], [], [f"2026-01-01T00:{m:02d}" for m in range(20)], [1, 2] * 10)
    assert zig["alternation_signals"] >= 1 and zig["verdict"] == "possible_tampering"
    assert S.over_adjustment([], [], [], [])["verdict"] is None


def test_12_13_sensitivity_and_frequency():
    t = {r["n"]: r for r in S.subgroup_size_and_sensitivity(1.0)["table"]}
    assert_close(t[1]["power"], 0.0228, 1e-4)
    assert_close(t[1]["arl1"], 43.9, 5e-2)
    assert_close(t[5]["power"], 0.2225, 1e-4)
    assert_close(t[9]["power"], 0.5, 1e-4)
    assert S.subgroup_size_and_sensitivity(1.0)["n_required"] == 9 and S.subgroup_size_and_sensitivity(1.5)["n_required"] == 4
    assert "EWMA" in S.subgroup_size_and_sensitivity(0.2)["recommendation"]
    with pytest.raises(ValueError):
        S.subgroup_size_and_sensitivity(0)
    f = S.sampling_frequency(370.4, 2.0, 3600, 600)
    assert f["hours_to_detect"] == 1.5 and f["hours_to_detect_without_correction"] == 2.0 and f["units_before_detection"] == 900
    assert_close(f["hours_between_false_alarms"], 370.4, 1e-2)
    half = S.sampling_frequency(370.4, 2.0, 1800, 600)
    assert half["hours_to_detect"] == 0.75 and half["false_alarms_per_day"] == pytest.approx(2 * f["false_alarms_per_day"])
    assert S.sampling_frequency(370.4, 2.0, 3600, 600, 0.1)["expected_nonconforming_units"] == pytest.approx(90)
    assert S.fraction_nonconforming_after_shift(8, 19, 13.5, 1.8, 0) == pytest.approx(0.0027, abs=0.003)
    with pytest.raises(__import__("app.errors", fromlist=["InvalidInterval"]).InvalidInterval):
        S.sampling_frequency(370, 2, 0)


def test_14_15_data_requirements():
    assert S.how_much_data_for_limits(4, 20)["limit_status"] == "trial" and not S.how_much_data_for_limits(4, 20)["may_freeze"]
    assert [S.how_much_data_for_limits(n, r)["limit_status"] for n, r in ((22, 110), (25, 125), (25, 75))] == ["provisional", "established", "provisional"]
    assert S.how_much_data_for_limits(100, 500)["review_proposed"] and S.how_much_data_for_limits(20, 20)["limit_status"] == "provisional"
    assert S.how_much_data_for_capability(10)["n_ok"] is False and S.how_much_data_for_capability(30)["n_ok"] and S.how_much_data_for_capability(100)["n_preferred"]
    assert S.how_much_data_for_capability(40, 25)["n_preferred"]
    assert S.capability_verdict(1.2, 0.8689) == "not_demonstrated" and S.capability_verdict(1.5, 1.4) == "demonstrated" and S.capability_verdict(1.5, 1.2, rule="point") == "demonstrated"


def test_16_resolution():
    assert S.measurement_resolution([4, 4, 4, 4], B, 1.7197)["status"] == "inadequate"
    r = S.measurement_resolution([0, 1, 2] * 7, [1, 2, 3, 4, 5], 0.6)
    assert r["n_distinct_ranges"] == 3 and r["status"] == "inadequate" and r["increment_over_sigma"] == pytest.approx(1 / 0.6)
    ok = S.measurement_resolution([0] + [1, 2, 3, 4, 5, 6] * 3 + [1], np.arange(0, 10, 0.4), 1.0)
    assert ok["n_distinct_ranges"] == 7 and ok["share_zero_ranges"] < 0.06 and ok["increment_over_sigma"] == pytest.approx(0.4) and ok["status"] == "adequate"
    assert S.measurement_resolution([0, 0, 0, 1, 2, 3, 4, 5], [1, 2, 3], 5.0)["status"] == "inadequate"          # 3 of 8 ranges are zero


def test_17_msa_status():
    assert S.measurement_system_first(5.84, 34.65, 24)["status"] == "acceptable"
    t = S.measurement_system_first(5.84, 34.65, 24, basis="tolerance")
    assert t["status"] == "unacceptable" and t["pct_grr_tol"] == 34.65 and t["pct_grr_tv"] == 5.84
    assert S.measurement_system_first(None, None, None)["status"] == "unknown"
    assert S.measurement_system_first(5.84, None, 24, datetime(2025, 9, 20), datetime(2026, 11, 20))["status"] == "expired"
    assert S.measurement_system_first(5.84, None, 24, datetime(2026, 1, 20), datetime(2026, 11, 20))["status"] == "acceptable"
    assert S.measurement_system_first(5.84, None, 3)["status"] == "conditional" and S.measurement_system_first(12, None, 9)["status"] == "conditional"
    assert_close(S.true_process_cp(1.0, 5.84), 1.0017, 1e-4)


def test_18_streams():
    r = S.stratification_and_mixed_streams({"1": B[:5], "2": B[5:10], "3": B[10:15], "4": B[15:]})
    assert_close(r["sigma2_between"], 1.1667, 1e-3)
    assert_close(r["between_share"], 0.318, 1e-3) and r["verdict"] == "single_stream" and r["recommendation"]
    rng = np.random.default_rng(1)
    m = S.stratification_and_mixed_streams({"a": rng.normal(10, 1, 20), "b": rng.normal(14, 1, 20)})
    assert m["verdict"] == "mixed" and m["p_value"] < 1e-4 and m["between_share"] == pytest.approx(0.89, abs=0.05)
    big = S.stratification_and_mixed_streams({str(i): rng.normal(i, 0.1, 5) for i in range(12)})
    assert "group charts" in big["recommendation"]
    assert S.stratification_and_mixed_streams({"a": [1, 1], "b": [1, 1]})["verdict"] == "single_stream"


def test_19_false_alarms():
    r = S.false_alarms_against_detection_speed(["WE1"], interval_s=3600)
    assert_close(r["arl0"], 370.4, 0.06) and r["needs_confirmation"] is False and r["hours_between_false_alarms"] == pytest.approx(r["arl0"])
    w = S.false_alarms_against_detection_speed(["WE1", "WE2", "WE3", "WE4"], interval_s=3600)
    assert_close(w["arl0"], 91.75, 0.01) and w["needs_confirmation"] is True and set(w["arl1_by_shift"]) == {0.5, 1.0, 1.5, 2.0}
    assert w["arl1_by_shift"][2.0] < w["arl1_by_shift"][1.0] < w["arl1_by_shift"][0.5] and w["false_alarms_per_month"] == pytest.approx(720 / w["arl0"])
    assert S.false_alarms_against_detection_speed(["WE1"], n=4)["arl1_by_shift"][1.5] < 3


def test_20_outliers():
    assert S.treat_outliers_carefully(True, "BAD_BATCH", "bad batch of material 17", 11, 1)["baseline_share_excluded"] == pytest.approx(1 / 11)
    for args in ((True, "X", None), (True, "X", "short"), (True, None, "long enough reason")):
        with pytest.raises(ValueError, match="REASON_REQUIRED"):
            S.treat_outliers_carefully(*args, 11, 1)
    with pytest.raises(PreconditionFailed) as e:
        S.treat_outliers_carefully(True, "X", "a long enough reason", 11, 3)
    assert e.value.code == "EXCLUSION_LIMIT_EXCEEDED" and e.value.status_code == 409
    assert S.treat_outliers_carefully(False, None, "excluded by mistake", 11, 3)["ok"]


def test_21_attribute_sample_size():
    a = S.attribute_chart_sample_size("binomial", 0.05, [100] * 10)
    assert a["status"] == "adequate" and a["expected_count_min"] == pytest.approx(5.0) and a["recommended_n_for_lcl"] == 172
    g = S.attribute_chart_sample_size("binomial", 0.004, [100] * 10)
    assert g["status"] == "inadequate" and g["recommended_chart"] == "G" and g["n_for_half_chance"] == 173 and g["n_for_expected_5"] == 1250 and g["expected_count_min"] == pytest.approx(0.4)
    p = S.attribute_chart_sample_size("poisson", 4.0, [1] * 10)
    assert p["status"] == "marginal" and p["recommended_chart"] == "exact limits" and p["recommended_n_for_lcl"] is None
    v = S.attribute_chart_sample_size("binomial", 0.05, [10] + [200] * 9)                 # judged on the 10th percentile of the sizes
    assert v["n_min"] < 200 and S.attribute_chart_sample_size("binomial", 0.0, [100])["recommended_chart"] == "G"
    with pytest.raises(ValueError):
        S.attribute_chart_sample_size("x", 0.1, [1])


def test_22_reaction_plan():
    assert S.signal_transition(None, "acknowledge") == "acknowledged" and S.signal_transition("open", "acknowledge_with_action") == "in_action"
    assert S.signal_transition("acknowledged", "start_action") == "in_action" and S.signal_transition("in_action", "close") == "closed"
    assert S.signal_transition("acknowledged", "close_no_cause") == "closed_no_cause"
    for cur, act in (("open", "close"), ("closed", "acknowledge"), ("in_action", "acknowledge")):
        with pytest.raises(PreconditionFailed) as e:
            S.signal_transition(cur, act)
        assert e.value.code == "INVALID_SIGNAL_TRANSITION"
    with pytest.raises(ValueError, match="action_text"):
        S.can_close("tool offset", None, "re-measured")
    with pytest.raises(ValueError, match="cause_code"):
        S.can_close(None, "reset", "ok")
    S.can_close("tool offset", "reset offset", "3 points in control")
    S.can_close(None, "investigated", "no recurrence", no_cause_found=True)
    now = datetime(2026, 1, 2, 12)
    sig = [dict(severity="high", status="open", detected_at=now - timedelta(minutes=30)),
           dict(severity="low", status="open", detected_at=now - timedelta(minutes=30)),
           dict(severity="medium", status="closed", detected_at=now - timedelta(hours=10), acknowledged_at=now - timedelta(hours=10) + timedelta(minutes=10),
                closed_at=now - timedelta(hours=6), cause_code="tool offset"),
           dict(severity="medium", status="closed_no_cause", detected_at=now - timedelta(hours=10), acknowledged_at=now - timedelta(hours=10) + timedelta(minutes=30),
                closed_at=now - timedelta(hours=2), cause_code=None)]
    m = S.reaction_metrics(sig, now)
    assert m["open"] == 2 and m["overdue"] == 1 and m["median_minutes_to_ack"] == 20 and m["median_hours_to_close"] == 6 and m["pct_closed_with_cause"] == 50


def test_23_revision():
    ev = {"started_at": datetime(2026, 4, 10)}
    with pytest.raises(PreconditionFailed) as e:
        S.recalculate_limits_only_after_a_real_change(None, "x" * 25, datetime(2026, 4, 10), datetime(2026, 5, 10), 25)
    assert e.value.code == "CHANGE_RECORD_REQUIRED"
    with pytest.raises(PreconditionFailed) as e:
        S.recalculate_limits_only_after_a_real_change(ev, "x" * 25, datetime(2026, 4, 5), datetime(2026, 5, 10), 25)
    assert e.value.code == "BASELINE_PREDATES_CHANGE"
    with pytest.raises(ValueError):
        S.recalculate_limits_only_after_a_real_change(ev, "short", datetime(2026, 4, 10), datetime(2026, 5, 10), 25)
    with pytest.raises(InsufficientData):
        S.recalculate_limits_only_after_a_real_change(ev, "x" * 25, datetime(2026, 4, 10), datetime(2026, 5, 10), 10)
    ok = S.recalculate_limits_only_after_a_real_change(ev, "tool replaced, new fixture", datetime(2026, 4, 10), datetime(2026, 5, 10), 25)
    assert ok["status"] == "approved" and ok["valid_from"] == datetime(2026, 4, 10) and ok["exception"] is False
    cr = S.recalculate_limits_only_after_a_real_change(ev, "tool replaced, new fixture", datetime(2026, 4, 10), datetime(2026, 5, 10), 25, critical=True, requested_by="a")
    assert cr["status"] == "pending_approval"
    assert S.recalculate_limits_only_after_a_real_change(ev, "tool replaced, new fixture", datetime(2026, 4, 10), datetime(2026, 5, 10), 25, critical=True, requested_by="a", approved_by="b")["status"] == "approved"
    assert S.recalculate_limits_only_after_a_real_change(ev, "tool replaced, new fixture", datetime(2026, 4, 10), datetime(2026, 5, 10), 25, critical=True, requested_by="a", approved_by="a")["status"] == "pending_approval"
    exc = S.recalculate_limits_only_after_a_real_change(None, "emergency revision approved by management", datetime(2026, 4, 10), datetime(2026, 5, 10), 25, override=True)
    assert exc["exception"] is True
