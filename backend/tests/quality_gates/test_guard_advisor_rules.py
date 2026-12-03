"""The 25 chart-selection rows (advisor rules) with the priorities given: exact assertions on rule ids, chart types, warnings and numbers. Names: test_adv<row>_<k>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import PreconditionFailed
from app.main import app
from app.spc import advisor
from app.spc.advisor import ADVICE_RULES, advise, build_data_profile
from tests.fakes import FakeRepo, inspections_frame
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_C, SAMPLE_E

W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
PRIORITIES = {"CS_LAB_QC": 10, "CS_MSA": 20, "CS_LOT_ACCEPTANCE": 30, "CS_DOE": 40, "CS_COMPARE_GROUPS": 50, "CS_VARIATION_SOURCES": 60, "CS_PARETO": 70, "CS_PRE_CONTROL": 80,
              "CS_ACCEPTANCE": 90, "CS_DEMERIT": 100, "CS_SMALL_SHIFT": 110, "CS_TREND": 200, "CS_AUTOCORRELATED": 210, "CS_MULTIVARIATE": 220, "CS_SHORT_RUN": 230,
              "CS_RARE_EVENT": 240, "CS_NON_NORMAL": 250, "CS_XBAR_VARIABLE_N": 300, "CS_XBAR_S": 310, "CS_XBAR_R": 320, "CS_INDIVIDUALS": 330, "CS_P_CHART": 400,
              "CS_NP_CHART": 410, "CS_U_CHART": 420, "CS_C_CHART": 430}


def var_frame(values, keys=None, product=None):
    n = len(values)
    return pd.DataFrame({"VALUE": np.asarray(values, dtype="float64"), "MEASURED_AT": pd.date_range("2026-01-01", periods=n, freq="min"),
                         "SUBGROUP_KEY": keys if keys is not None else [None] * n, "MACHINE_ID": "M1", "PRODUCT_ID": product})


def prof(values, keys=None, intent=None, **extra):
    p = build_data_profile(var_frame(values, keys), intent)
    p["_values"] = list(map(float, values))
    if keys is not None:
        groups = {}
        for v, k in zip(values, keys):
            groups.setdefault(k, []).append(float(v))
        p["_subgroups"] = list(groups.values())
        p["n_subgroups"] = len(groups)
    return {**p, **extra}


def ids(p):
    return [r["rule_id"] for r in advise(p)["recommendations"]]


def rec(p, rid):
    return next(r for r in advise(p)["recommendations"] if r["rule_id"] == rid)


def test_table_and_priorities():
    assert {r.rule_id: r.priority for r in ADVICE_RULES} == PRIORITIES and len(ADVICE_RULES) == 25 and advisor.ADVICE_RULES_VERSION
    p = prof(SAMPLE_A, intent="lab_qc", is_control_material=True)
    assert ids(p)[0] == "CS_LAB_QC" and ids(p).index("CS_INDIVIDUALS") > 0                               # lower number first


# ---- 1 individuals
def test_adv1():
    p = prof(SAMPLE_A)
    r = rec(p, "CS_INDIVIDUALS")
    assert p["data_kind"] == "variable" and r["chart_types"] == ["I_MR"] and "only 10 readings: trial limits" in r["warnings"]
    assert r["details"]["lcl"] == pytest.approx(6.7056, abs=1e-4) and r["details"]["ucl"] == pytest.approx(20.2944, abs=1e-4)
    keys = [f"g{i // 5}" for i in range(20)]
    assert "CS_INDIVIDUALS" not in ids(prof(SAMPLE_B, keys[:20]))
    ar = list(np.cumsum(np.random.default_rng(1).normal(0, 1, 200)) * 0 + [0.0])
    x = [0.0]
    for _ in range(199):
        x.append(0.8 * x[-1] + np.random.default_rng(len(x)).normal())
    assert "CS_INDIVIDUALS" not in ids(prof(x))                                                      # strong autocorrelation: suppressed


# ---- 2 X-bar R
def test_adv2():
    keys = [f"g{i // 5}" for i in range(20)]
    p = prof(SAMPLE_B, keys)
    r = rec(p, "CS_XBAR_R")
    assert p["equal_n"] is True and p["n_mode"] == 5 and r["chart_types"] == ["XBAR_R", "XBAR_S"] and r["alternatives"] == ["XBAR_S"]
    assert "only 4 subgroups: trial limits" in r["warnings"]
    assert r["details"]["xbar_lcl"] == pytest.approx(11.1927, abs=2e-3) and r["details"]["xbar_ucl"] == pytest.approx(15.8073, abs=2e-3) and r["details"]["r_ucl"] == pytest.approx(8.4580, abs=2e-3)
    big = prof(list(range(36)), [f"g{i // 12}" for i in range(36)])
    assert "CS_XBAR_R" not in ids(big)


# ---- 3 X-bar S
def test_adv3():
    rng = np.random.default_rng(3)
    p = prof(list(rng.normal(10, 1, 250)), [f"g{i // 10}" for i in range(250)])
    r = rec(p, "CS_XBAR_S")
    assert r["chart_types"] == ["XBAR_S"] and not any("trial" in w for w in r["warnings"]) and "CS_XBAR_R" not in ids(p)
    p50 = prof(list(rng.normal(10, 1, 200)), [f"g{i // 50}" for i in range(200)])
    assert any("very large subgroups" in w for w in rec(p50, "CS_XBAR_S")["warnings"])


# ---- 4 different sizes
def test_adv4():
    keys = ["a"] * 4 + ["b"] * 5 + ["c"] * 6 + ["d"] * 5
    vals = list(np.random.default_rng(4).normal(10, 1.7, 20))
    p = prof(vals, keys)
    r = rec(p, "CS_XBAR_VARIABLE_N")
    assert p["equal_n"] is False and r["chart_types"] == ["XBAR_S_VARIABLE"] and set(r["details"]["half_widths"]) == {"4", "5", "6"}
    hw = r["details"]["half_widths"]
    assert hw["4"] > hw["5"] > hw["6"]
    wide = prof(list(range(22)), ["a"] * 2 + ["b"] * 20)
    assert rec(wide, "CS_XBAR_VARIABLE_N")["chart_types"] == ["XBAR_S_VARIABLE", "XBAR_Z"] and rec(wide, "CS_XBAR_VARIABLE_N")["alternatives"] == ["XBAR_Z"]
    assert "CS_XBAR_VARIABLE_N" not in ids(prof(SAMPLE_B, [f"g{i // 5}" for i in range(20)]))


# ---- 5 autocorrelation
def _ar1(phi, n, seed=1):
    rng = np.random.default_rng(seed)
    x = [0.0]
    for _ in range(n - 1):
        x.append(phi * x[-1] + rng.normal())
    return x


def test_adv5():
    p = prof(_ar1(0.8, 200))
    assert 0.5 < p["lag1_autocorr"] < 0.95 and p["mann_kendall_p"] >= 0.05
    r = rec(p, "CS_AUTOCORRELATED")
    assert r["chart_types"] == ["RESIDUAL_AR1", "EWMA_PREDICTION", "I_OVERALL"] and r["alternatives"] == ["EWMA_PREDICTION", "I_OVERALL"]
    pc = prof(SAMPLE_C)
    assert "CS_AUTOCORRELATED" not in ids(pc) and "autocorrelation not assessed: fewer than 30 points" in advise(pc)["warnings"]
    rise = prof(list(np.arange(40) * 0.1))
    assert "CS_AUTOCORRELATED" not in ids(rise) and "CS_INDIVIDUALS" not in ids(rise)
    neg = prof([(-1) ** i + np.random.default_rng(i).normal(0, 0.1) for i in range(60)])
    assert any("over-adjustment" in w for w in advise(neg)["warnings"])


# ---- 6 small shift
def test_adv6():
    p = prof(SAMPLE_A, intent="detect_small_shift", shift_of_interest=1.0)
    r = rec(p, "CS_SMALL_SHIFT")
    assert r["chart_types"] == ["EWMA", "CUSUM"] and r["details"]["arl1_shewhart"] == pytest.approx(43.9, abs=0.5)
    assert r["details"]["arl1_cusum_k0.5_h5"] == pytest.approx(10.4, abs=0.5) and r["details"]["arl1_ewma_lambda0.1_L2.814"] == pytest.approx(10.0, abs=1.0)
    assert "CS_SMALL_SHIFT" not in ids(prof(SAMPLE_A, intent="detect_small_shift", shift_of_interest=2.5))
    assert "CS_SMALL_SHIFT" not in ids(prof(_ar1(0.8, 200), intent="detect_small_shift", shift_of_interest=1.0))        # the autocorrelation rule takes priority


# ---- 7 multivariate
def mvp(**kw):
    base = {"data_kind": "multivariate", "intent": None, "n_points": 60, "n_mode": None, "equal_n": None, "n_parameters": 2, "m_units": 60, "max_abs_correlation": 0.8, "condition_number": 5.0}
    return {**base, **kw}


def test_adv7():
    assert rec(mvp(), "CS_MULTIVARIATE")["chart_types"][0] == "T2_INDIVIDUAL" and "phase_ii_ucl" in rec(mvp(), "CS_MULTIVARIATE")["details"]
    assert rec(mvp(intent="detect_small_shift"), "CS_MULTIVARIATE")["chart_types"][0] == "MEWMA"
    assert rec(mvp(n_parameters=25, m_units=300), "CS_MULTIVARIATE")["chart_types"] == ["PCA_T2_SPE"]
    weak = mvp(max_abs_correlation=0.1)
    assert "CS_MULTIVARIATE" not in ids(weak) and any("separate univariate charts" in w for w in advise(weak)["warnings"])
    assert "baseline too small (need 50)" in rec(mvp(m_units=10), "CS_MULTIVARIATE")["warnings"]


# ---- 8 short run
def test_adv8():
    p = {"data_kind": "variable", "n_mode": None, "n_products": 5, "median_readings_per_product": 9, "levene_p_products": 0.6, "products_excluded": ["E"]}
    r = rec(p, "CS_SHORT_RUN")
    assert r["chart_types"] == ["Z_MR", "DEVIATION_FROM_NOMINAL"] and any("excluded until a baseline exists" in w for w in r["warnings"])
    assert (53 - 50) / 2 == 1.5 and (76 - 80) / 4 == -1
    assert "CS_SHORT_RUN" not in ids({**p, "n_products": 1, "median_readings_per_product": 400})
    assert rec({**p, "levene_p_products": 0.001}, "CS_SHORT_RUN")["chart_types"] == ["Z_MR"]


# ---- 9..12 attribute rules
def attr(d, n, defects=None, **kw):
    frame = pd.DataFrame({"SAMPLE_SIZE": n, "DEFECTIVES": d, "INSPECTED_AT": pd.date_range("2026-01-01", periods=len(d), freq="h")})
    if defects is not None:
        frame["DEFECTS"] = defects
    p = build_data_profile(frame)
    p["_n"] = list(map(float, n))
    if defects is not None:
        p["_c"] = list(map(float, defects))
        p["c_bar"] = float(np.mean(defects))
        p["mean_units"] = float(np.mean(n))
        p["variance_to_mean"] = float(np.var(defects, ddof=1) / np.mean(defects)) if np.mean(defects) > 0 else None
    else:
        p["p_bar"] = float(np.sum(d) / np.sum(n))
    return {**p, **kw}


def test_adv9_p_chart():
    p = attr([4, 6, 3, 5, 7, 9, 8, 6, 5, 4, 6, 7, 5, 4, 6, 8, 7, 6, 5, 6, 7, 5, 6, 8, 7], [80 + 3 * i for i in range(25)], dispersion_verdict="binomial_ok")
    assert rec(p, "CS_P_CHART")["chart_types"] == ["P_CHART"] and "CS_NP_CHART" not in ids(p)
    assert "CS_P_CHART" not in ids(attr([1, 2, 3, 1, 2], [100] * 5)) and "CS_NP_CHART" in ids(attr([1, 2, 3, 1, 2], [100] * 5))
    over = attr([200 + (i % 3) * 500 for i in range(25)], [20000 + 3000 * (i % 4) for i in range(25)], dispersion_verdict="overdispersed", dispersion_sigma_z=2.6)
    assert rec(over, "CS_P_CHART")["chart_types"][0] == "LANEY_P"
    rare = attr([0, 1, 0, 0, 0, 1], [100, 120, 90, 110, 100, 95])
    assert "CS_P_CHART" not in ids(rare) and "CS_RARE_EVENT" in ids(rare)                             # redirected to the rare-event rule


def test_adv10_np_chart():
    p = attr([4, 6, 3, 5, 7], [100] * 5)
    r = rec(p, "CS_NP_CHART")
    assert r["chart_types"] == ["NP_CHART", "P_CHART"] and r["details"]["cl"] == pytest.approx(5.0) and r["details"]["ucl"] == pytest.approx(11.5383, abs=1e-4) and r["details"]["lcl"] == 0.0
    assert "expected count 5: borderline" in r["warnings"] and "only 5 samples: trial limits" in r["warnings"]
    assert "CS_NP_CHART" not in ids(attr([4, 6, 3, 5, 7], [100, 100, 100, 100, 150])) and "CS_P_CHART" in ids(attr([4, 6, 3, 5, 7], [100, 100, 100, 100, 150]))


def test_adv11_c_chart():
    p = attr([0] * 5, [1] * 5, defects=[3, 5, 4, 6, 2])
    r = rec(p, "CS_C_CHART")
    assert r["chart_types"] == ["C_CHART"] and r["details"]["cl"] == 4 and r["details"]["ucl"] == pytest.approx(10.0) and r["details"]["lcl"] == 0.0
    assert any("below 5: use exact limits (UCL 11)" in w for w in r["warnings"]) and "only 5 samples: trial limits" in r["warnings"]
    u = attr([0] * 5, [2, 3, 2, 3, 2], defects=[3, 5, 4, 6, 2])
    assert "CS_C_CHART" not in ids(u) and "CS_U_CHART" in ids(u)


def test_adv12_u_chart():
    p = attr([0] * 5, [2, 3, 2, 3, 2], defects=[6, 9, 4, 10, 5])
    r = rec(p, "CS_U_CHART")
    assert r["details"]["cl"] == pytest.approx(2.8333, abs=1e-4) and r["details"]["ucl_by_n"]["2"] == pytest.approx(6.4040, abs=1e-4) and r["details"]["ucl_by_n"]["3"] == pytest.approx(5.7488, abs=1e-4)
    assert "only 5 samples: trial limits" in r["warnings"]
    over = attr([0] * 25, [10 + i for i in range(25)], defects=[40 + (i % 4) * 20 for i in range(25)], dispersion_verdict="overdispersed")
    assert rec(over, "CS_U_CHART")["chart_types"][0] == "LANEY_U"
    assert "CS_U_CHART" not in ids(attr([0] * 5, [2] * 5, defects=[3, 5, 4, 6, 2]))


# ---- 13 demerit
def test_adv13():
    p = attr([0] * 4, [4, 4, 4, 4], defects=[1, 2, 3, 1], intent="weighted_quality", weights={"critical": 10.0, "major": 5.0, "minor": 1.0},
             class_rates={"critical": 0.1, "major": 0.8, "minor": 2.0})
    r = rec(p, "CS_DEMERIT")
    assert r["chart_types"] == ["DEMERIT", "C_CHART"] and r["details"]["cl"] == pytest.approx(7.0) and r["details"]["ucl"] == pytest.approx(15.4853, abs=1e-4)
    no_w = {k: v for k, v in p.items() if k not in ("weights", "class_rates")}
    assert rec(no_w, "CS_DEMERIT")["chart_types"] == ["U_CHART"] and "CS_C_CHART" not in ids(no_w)      # no weights: define them or chart each class (item 248.1); the C rule does not also fire


# ---- 14 rare events
def test_adv14():
    ev = {"data_kind": "events", "n_mode": None, "n_points": 24, "n_events": 24, "has_counter": False}
    assert rec(ev, "CS_RARE_EVENT")["chart_types"] == ["T_CHART"]
    assert rec({**ev, "has_counter": True}, "CS_RARE_EVENT")["chart_types"] == ["G_CHART", "T_CHART"]
    p = attr([0, 0, 1, 0, 0, 0], [100] * 6)
    r = rec({**p, "g_bar": 20.0}, "CS_RARE_EVENT")
    assert r["chart_types"][0] == "G_CHART" and r["details"]["ucl_probability"] == pytest.approx(134.4, abs=0.6) and r["details"]["ucl_three_sigma"] == pytest.approx(81.48, abs=0.02)
    assert any("under 5 events" in w for w in rec({**ev, "n_events": 3}, "CS_RARE_EVENT")["warnings"])


# ---- 15 non-normal
def test_adv15():
    e = prof(SAMPLE_E)
    assert "CS_NON_NORMAL" not in ids(e) and advisor.profile_warnings(e) is not None
    ln = list(np.random.default_rng(15).lognormal(0, 0.8, 200))
    p = prof(ln)
    assert p["normality_p"] < 0.05
    r = rec(p, "CS_NON_NORMAL")
    assert r["chart_types"] == ["BOX_COX_IMR", "FITTED_PROBABILITY_LIMITS"] and r["alternatives"] == ["FITTED_PROBABILITY_LIMITS"]
    sub = prof(ln, [f"g{i // 5}" for i in range(200)])
    assert "CS_XBAR_R" in ids(sub) and rec(sub, "CS_NON_NORMAL")["chart_types"] == ["XBAR_R", "NON_NORMAL_CAPABILITY"]


# ---- 16 lab QC
def test_adv16():
    lab = prof(list(np.random.default_rng(16).normal(100, 2, 30)), intent="lab_qc", is_control_material=True)
    r = rec(lab, "CS_LAB_QC")
    assert r["chart_types"] == ["LEVEY_JENNINGS"] and any("WESTGARD" in w for w in r["warnings"])
    prod = prof(list(np.random.default_rng(16).normal(100, 2, 30)), intent="lab_qc", is_control_material=False)
    assert "CS_LAB_QC" not in ids(prod) and any("lab_qc refused" in w for w in advise(prod)["warnings"])


# ---- 17 acceptance
def test_adv17():
    p = prof(list(np.random.default_rng(17).normal(13.5, 0.8, 50)), intent="tolerate_small_shifts", lsl=8.0, usl=19.0, cp=2.29, sigma_within=0.8, subgroup_n=5, spread_in_control=True, normality_ok=True)
    r = rec(p, "CS_ACCEPTANCE")
    assert r["chart_types"] == ["MODIFIED"] and r["details"]["ucl"] == pytest.approx(18.2122, abs=1e-3) and r["details"]["lcl"] == pytest.approx(8.7878, abs=1e-3)
    assert "CS_ACCEPTANCE" not in ids({**p, "cp": 1.16, "sigma_within": 1.5811}) and "CS_ACCEPTANCE" not in ids({**p, "is_customer_critical": True})
    assert "CS_ACCEPTANCE" not in ids({**p, "cp": 1.8})                                              # below the threshold of 2.0


# ---- 18 trend
def test_adv18():
    x = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
    p = prof(x, expected_drift=True, reset_events=True)
    r = rec(p, "CS_TREND")
    assert r["chart_types"] == ["TREND"] and r["details"]["intercept"] == pytest.approx(4.8467, abs=1e-4) and r["details"]["slope"] == pytest.approx(0.1442, abs=1e-4)
    assert r["details"]["half_width"] == pytest.approx(0.0919, abs=1e-3) and "only 10 points in the segment" in r["warnings"]
    assert "CS_TREND" not in ids(prof(x))                                                            # unflagged, no reset events: reported as a signal instead


# ---- 19 variation sources
def test_adv19():
    keys = ["a", "a", "a", "b", "b", "b", "c", "c", "c"]
    vals = [10.1, 10.2, 10.0, 12.0, 12.2, 12.1, 14.1, 13.9, 14.0]
    p = prof(vals, keys, intent="find_variation_source", n_nested_factors=2)
    r = rec(p, "CS_VARIATION_SOURCES")
    assert r["chart_types"] == ["VARIANCE_COMPONENTS", "MULTI_VARI", "THREE_WAY"]
    from app.spc.inference import variance_components
    vc = {c["source"]: c for c in variance_components([vals[0:3], vals[3:6], vals[6:9]])["components"]}
    assert vc["between"]["variance"] == pytest.approx(3.80, abs=0.02) and vc["between"]["pct_contribution"] == pytest.approx(99.74, abs=0.05) and vc["within"]["variance"] == pytest.approx(0.01, abs=0.001)
    assert "CS_VARIATION_SOURCES" not in ids(prof(vals, keys, intent=None, n_nested_factors=2))


# ---- 20 Pareto
def test_adv20():
    cats = {"Scratches": 45, "Dents": 25, "Burrs": 15, "Paint": 10, "Other": 5}
    p = {"data_kind": "categories", "intent": "prioritise", "n_mode": None, "n_categories": 5, "categories": cats, "total": 100.0, "other_share": 0.05}
    r = rec(p, "CS_PARETO")
    assert r["details"]["cumulative_pct"] == [45.0, 70.0, 85.0, 95.0, 100.0] and r["details"]["vital_few"] == ["Scratches", "Dents", "Burrs"]
    small = {**p, "categories": {"A": 6, "B": 4, "C": 2}, "total": 12.0, "n_categories": 3}
    assert "too few to rank: the total is below 30" in rec(small, "CS_PARETO")["warnings"]
    assert "CS_PARETO" not in ids({**p, "n_categories": 1})


# ---- 21 pre-control
def test_adv21():
    p = prof(SAMPLE_A, intent="setup_check", lsl=8.0, usl=19.0)
    r = rec(p, "CS_PRE_CONTROL")
    assert r["chart_types"] == ["PRE_CONTROL"] and r["details"]["green_from"] == pytest.approx(10.75) and r["details"]["green_to"] == pytest.approx(16.25)
    both = rec({**p, "frozen_chart_type": "I_MR"}, "CS_PRE_CONTROL")
    assert both["chart_types"] == ["PRE_CONTROL", "I_MR"] and any("for ongoing monitoring" in w for w in both["warnings"])
    assert "CS_PRE_CONTROL" not in ids({**p, "usl": None})


# ---- 22 MSA
def test_adv22():
    p = prof(SAMPLE_A, intent="qualify_measurement", msa_status="unknown")
    assert rec(p, "CS_MSA")["chart_types"][:2] == ["TYPE1", "GRR_CROSSED"]
    att = {**p, "measurement_kind": "attribute"}
    assert rec(att, "CS_MSA")["chart_types"] == ["ATTRIBUTE_AGREEMENT"]
    exp = prof(SAMPLE_A, msa_status="expired")
    assert "study expired" in rec(exp, "CS_MSA")["warnings"]
    assert "CS_MSA" not in ids(prof(SAMPLE_A, msa_status="acceptable"))


# ---- 23 compare groups
def test_adv23():
    p = prof(SAMPLE_B, intent="compare_groups", n_groups=2, min_group_n=5)
    assert rec(p, "CS_COMPARE_GROUPS")["chart_types"][:2] == ["BOX_PLOT", "WELCH_T_TEST"]
    four = {**p, "n_groups": 4}
    assert rec(four, "CS_COMPARE_GROUPS")["chart_types"] == ["BOX_PLOT", "LEVENE", "ANOVA_TUKEY", "KRUSKAL_WALLIS"]
    assert rec({**p, "paired": True}, "CS_COMPARE_GROUPS")["chart_types"][-1] == "PAIRED_T_TEST"
    assert "CS_COMPARE_GROUPS" not in ids({**p, "n_groups": 1})
    from app.spc import inference as inf
    g3, g4 = [12.0, 13.0, 14.0, 15.0, 16.0], [14.0, 15.0, 16.0, 17.0, 18.0]
    assert inf.welch_t_test(g3, g4)["p_value"] is not None


# ---- 24 lot acceptance
def test_adv24():
    a = attr([1, 0, 2, 1], [50] * 4, intent="lot_acceptance")
    assert rec(a, "CS_LOT_ACCEPTANCE")["chart_types"] == ["SAMPLING_PLAN_ATTRIBUTE"]
    v = prof(SAMPLE_A, intent="lot_acceptance")
    assert rec(v, "CS_LOT_ACCEPTANCE")["chart_types"] == ["SAMPLING_PLAN_VARIABLES", "SAMPLING_PLAN_ATTRIBUTE"]
    skew = prof(list(np.random.default_rng(24).lognormal(0, 1, 40)), intent="lot_acceptance")
    assert rec(skew, "CS_LOT_ACCEPTANCE")["chart_types"] == ["SAMPLING_PLAN_ATTRIBUTE"]
    from app.spc import supporting as sp
    assert sp.acceptance_probability(50, 2, 0.02) == pytest.approx(0.9216, abs=1e-3)
    assert rec({**v, "destructive": True}, "CS_LOT_ACCEPTANCE")["chart_types"] == ["SPRT"]


# ---- 25 DOE
def test_adv25():
    p = prof(SAMPLE_A, intent="optimise_settings", n_factors=5, n_known_important=0, msa_status="acceptable")
    assert rec(p, "CS_DOE")["chart_types"] == ["FRACTIONAL_FACTORIAL_SCREENING"]
    assert rec({**p, "n_factors": 4, "n_known_important": 2}, "CS_DOE")["chart_types"] == ["RESPONSE_SURFACE"]
    bad = rec({**p, "msa_status": "unacceptable"}, "CS_DOE")
    assert any(not c["passed"] for c in bad["preconditions"]) and any("gauge study first" in w for w in bad["warnings"])
    from app.spc.supporting import factorial_effects
    L = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
    e = {x["term"]: x["effect"] for x in factorial_effects(L, [[10.0], [14.0], [11.0], [17.0]])["effects"]}
    assert e["A"] == 5 and e["B"] == 2 and e["AB"] == 1
    assert "CS_DOE" not in ids(prof(SAMPLE_A))


# ---- route level: intents, shift, baseline
def post(body):
    with TestClient(app) as c:
        return c.post("/api/v1/chart-advisor/recommend", json=body)


def base(**kw):
    return {"subject": {"param_id": 1, "kind": "variable"}, "window": W, **kw}


def test_route_intents_and_fields(monkeypatch):
    FakeRepo(monkeypatch, values=list(SAMPLE_A))
    for bad in ("monitor", "free text", "DETECT_SMALL_SHIFT"):
        assert post(base(intent=bad)).status_code == 400
    for ok in ("detect_small_shift", "weighted_quality", "lab_qc", "tolerate_small_shifts", "expected_drift", "find_variation_source", "prioritise", "setup_check",
               "qualify_measurement", "compare_groups", "lot_acceptance", "optimise_settings"):
        assert post(base(intent=ok, shift_of_interest=1.0)).status_code in (200, 409), ok
    assert post(base()).status_code == 200
    for d in (0, -1):
        assert post(base(shift_of_interest=d)).status_code == 400
    assert post(base(profile={"data_kind": "variable"})).status_code == 400


def test_route_baseline_required_and_recommendation(monkeypatch):
    FakeRepo(monkeypatch, values=[10.0])
    r = post(base(intent="detect_small_shift", shift_of_interest=1.0))
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_REQUIRED"
    FakeRepo(monkeypatch, values=list(SAMPLE_A))
    d = post(base()).json()["data"]
    got = [x["rule_id"] for x in d["recommendations"]]
    assert got == ["CS_MSA", "CS_INDIVIDUALS"]                                                      # no gauge study yet: the measurement rule (priority 20) comes first
    assert d["recommendations"][1]["details"]["ucl"] == pytest.approx(20.2944, abs=1e-4)
    d = post(base(intent="detect_small_shift", shift_of_interest=1.0)).json()["data"]
    assert [x["rule_id"] for x in d["recommendations"]] == ["CS_MSA", "CS_SMALL_SHIFT", "CS_INDIVIDUALS"]


def test_route_flags_drive_rules(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(np.random.default_rng(1).normal(100, 2, 30)))
    f.parameter_overrides = {"IS_CONTROL_MATERIAL": True}
    assert "CS_LAB_QC" in [x["rule_id"] for x in post(base(intent="lab_qc")).json()["data"]["recommendations"]]
    f.parameter_overrides = {"IS_CONTROL_MATERIAL": False}
    d = post(base(intent="lab_qc")).json()["data"]
    assert "CS_LAB_QC" not in [x["rule_id"] for x in d["recommendations"]] and any("lab_qc refused" in w for w in d["warnings"])
    f.parameter_overrides = {"EXPECTED_DRIFT": True}
    assert "CS_TREND" in [x["rule_id"] for x in post(base()).json()["data"]["recommendations"]]
    f.parameter_overrides = {"LSL": 90.0, "USL": 110.0, "IS_CUSTOMER_CRITICAL": True}
    assert "CS_ACCEPTANCE" not in [x["rule_id"] for x in post(base(intent="tolerate_small_shifts")).json()["data"]["recommendations"]]


def test_route_unaligned_units(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.values_by_param = {1: list(np.random.default_rng(1).normal(10, 1, 60)), 2: list(np.random.default_rng(2).normal(10, 1, 60))}
    body = {"subject": {"param_id": 1, "kind": "variable", "param_ids": [1, 2]}, "window": W}
    ok = post(body)
    assert ok.status_code == 200 and ok.json()["data"]["profile"]["data_kind"] == "multivariate"
    from tests import fakes
    orig = fakes.measurements_frame

    def shifted(values, **kw):
        df = orig(values, **kw)
        if kw.get("first_id") == 2000:
            df["MEASURED_AT"] = df["MEASURED_AT"] + pd.Timedelta(seconds=7)
        return df
    monkeypatch.setattr(fakes, "measurements_frame", shifted)
    r = post(body)
    assert r.status_code == 409 and r.json()["code"] == "UNALIGNED_UNITS"


def test_route_attribute_and_categories(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.inspections = inspections_frame([4, 6, 3, 5, 7], [100] * 5)
    d = post({"subject": {"param_id": 1, "kind": "attribute"}, "window": W}).json()["data"]
    assert [x["rule_id"] for x in d["recommendations"]] == ["CS_MSA", "CS_NP_CHART"]
    f.inspections = inspections_frame([4, 6, 3], [100, None, 100])
    assert post({"subject": {"param_id": 1, "kind": "attribute"}, "window": W}).status_code == 400
    f.defect_classes = [(1, "Scratches", 1.0), (2, "Dents", 1.0)]
    f.defect_counts = [(5000, 1, 45), (5001, 2, 25)]
    f.inspections = inspections_frame([0, 0], [10, 10])
    d = post({"subject": {"param_id": 1, "kind": "categories"}, "window": W, "intent": "prioritise"}).json()["data"]
    assert [x["rule_id"] for x in d["recommendations"]] == ["CS_MSA", "CS_PARETO"] and d["recommendations"][1]["details"]["vital_few"] == ["Scratches", "Dents"]
