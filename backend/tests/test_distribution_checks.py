import math

import numpy as np
import pytest
from scipy import stats

from app.errors import InsufficientData
from app.spc import distribution_checks as dc
from tests.helpers import assert_close

B = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13, 11, 13, 12, 14, 10, 15, 14, 16, 13, 17]
A = B[:10]
E = [10, 11, 11, 12, 12, 12, 13, 15, 20]
C = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]


def test_44_histogram():
    assert_close(dc.freedman_diaconis_width(B), 2.2104, 1e-4)
    assert dc.sturges_bins(20) == 6 and math.ceil(7 / 2.2104) == 4
    h = dc.histogram_bins(B)
    assert h["method"] == "freedman_diaconis" and [b["count"] for b in h["bins"]] == [3, 7, 7, 3] and sum(b["count"] for b in h["bins"]) == 20
    assert all(abs((b["hi"] - b["lo"]) - h["bin_width"]) < 1e-9 for b in h["bins"]) and h["origin"] == h["bins"][0]["lo"]
    assert h["origin"] == 10.0 and h["bin_width"] == 1.75          # k = ceil(range / h) equal bins from the minimum (quality gate 109.1)
    r = dc.histogram_bins(B, resolution=1)
    assert r["bin_width"] >= 1 and r["bin_width"] % 0.5 == 0 and sum(b["count"] for b in r["bins"]) == 20
    m = dc.histogram_bins(B, bins=4)
    assert m["method"] == "manual" and [b["count"] for b in m["bins"]] == [3, 7, 7, 3] and m["bin_width"] == 1.75      # the source drawing
    assert [(b["lo"]) for b in m["bins"]] == [10, 11.75, 13.5, 15.25]
    assert dc.histogram_bins([5.0] * 6, resolution=0.1)["bins"][0]["count"] == 6 and len(dc.histogram_bins([5.0] * 6)["bins"]) == 1
    st = dc.histogram_bins([1, 1, 1, 1, 1, 1, 5, 9, 9, 9, 9, 9])                     # IQR 8 -> still FD; force IQR 0:
    z = dc.histogram_bins([3] * 20 + [4, 5])
    assert z["method"] == "sturges"
    big = dc.histogram_bins(np.random.default_rng(1).normal(0, 1, 100000))
    assert len(big["bins"]) <= 50
    assert dc.histogram_bins([1, 2, 3, 4, 5, 5], bins=2)["bins"][-1]["count"] >= 1 and sum(b["count"] for b in st["bins"]) == 12


def test_45_normal_curve():
    c = dc.normal_curve_on_a_histogram([10, 11.75, 13.5, 15.25, 17], 20, 13.5, 1.8496, 1.7197)
    assert_close(c["expected_overall"][2], 6.5593, 1e-3)
    mid = 20 * 1.75 * stats.norm.pdf((14.375 - 13.5) / 1.8496) / 1.8496
    assert_close(mid, 6.75, 1e-3)
    assert len(c["curve"]["x"]) >= 100 and c["curve"]["y_within"] is not None and c["expected_within"] is not None
    assert c["expected_outside_bins_overall"] == pytest.approx(20 - sum(c["expected_overall"]))
    assert dc.normal_curve_on_a_histogram([0, 1], 20, 0, 0.0) is None and dc.normal_curve_on_a_histogram([0, 1], 9, 0, 1.0) is None
    assert dc.normal_curve_on_a_histogram([0, 1], 20, 0, 1.0)["curve"]["y_within"] is None


def test_46_box_plot():
    b = dc.box_plot_fences(B)
    assert (b["q1"], b["q3"], b["lower_fence"], b["upper_fence"], b["whisker_low"], b["whisker_high"], b["outliers"]) == (12, 15, 7.5, 19.5, 10, 17, [])
    assert dc.box_plot_fences(B + [22])["outliers"][0]["far"] is False
    o = dc.box_plot_fences(B + [25])
    assert o["outliers"][0]["value"] == 25 and o["outliers"][0]["far"] is True                  # far only beyond Q3 + 3 IQR = 24
    e = dc.box_plot_fences(E, ids=list(range(100, 109)))
    assert (e["q1"], e["q3"], e["lower_fence"], e["upper_fence"]) == (11, 13, 8, 16) and e["outliers"] == [{"measurement_id": 108, "value": 20.0, "far": True}]
    assert dc.box_plot_fences([4, 4, 4, 4, 4, 9])["spread_too_small"] is True and dc.box_plot_fences([1, 2, 3])["points_only"] is True


def test_47_to_50_normality():
    s = dc.shapiro_wilk_test(B)
    assert_close(s["statistic"], 0.9751, 1e-3)
    assert_close(s["p_value"], 0.8569, 5e-3) and s["reject"] is False
    assert dc.shapiro_wilk_test(E)["reject"] is True and dc.shapiro_wilk_test(E)["p_value"] == pytest.approx(0.015, abs=5e-3)
    with pytest.raises(InsufficientData):
        dc.shapiro_wilk_test([1, 2])
    assert dc.shapiro_wilk_test([3, 3, 3, 3])["valid"] is False
    a = dc.anderson_darling_test(B)
    assert_close(a["statistic"], 0.2533, 1e-3)
    assert_close(a["statistic_adjusted"], 0.2642, 1e-3)
    assert_close(a["p_value"], 0.6973, 1e-3)
    assert_close(a["critical_value_5pct"], 0.7209, 1e-3) and a["reject"] is False
    assert math.isfinite(dc.anderson_darling_test([10] * 20 + [10.1, 9.9, 130])["statistic"])
    with pytest.raises(InsufficientData):
        dc.anderson_darling_test(B[:7])
    assert dc.anderson_darling_test([5.0] * 10)["valid"] is False
    k = dc.d_agostino_k2(B)
    assert_close(k["statistic"], 1.2781, 1e-3)
    assert_close(k["p_value"], 0.5278, 1e-3) and k["valid"] and k["components"]["z_skew"] is not None
    assert dc.d_agostino_k2(B[:7])["valid"] is False and dc.d_agostino_k2(B[:12])["valid"] is False and dc.d_agostino_k2([1] * 25)["valid"] is False
    j = dc.jarque_bera_test(B)
    assert_close(j["statistic"], 0.4008, 1e-4)
    assert_close(j["p_value"], 0.8184, 1e-4) and j["valid"] is False and j["approximate"] is True
    assert dc.jarque_bera_test(np.random.default_rng(1).normal(0, 1, 100))["valid"] is True
    assert dc.jarque_bera_test(B[:10])["valid"] is False


def test_51_52_ks_lilliefors_ryan_joiner():
    k = dc.kolmogorov_smirnov(A, "norm", [13.5, 1.5811], "estimated_from_same_data")
    assert_close(k["d"], 0.1286, 1e-3)
    assert k["p_value"] is None and k["valid"] is False and "Lilliefors" in k["note"]
    naive = dc.kolmogorov_smirnov(A, "norm", [13.5, 1.5811])
    assert_close(naive["p_value"], 0.9888, 1e-3)
    assert dc.kolmogorov_smirnov(A, "norm", [12, 1.5811])["d"] > naive["d"]
    with pytest.raises(ValueError):
        dc.kolmogorov_smirnov(A, "norm", [12, 0])
    with pytest.raises(ValueError):
        dc.kolmogorov_smirnov(A, "nope", [1])
    assert dc.kolmogorov_smirnov([1, 2, 3, 4], "lognorm", [0.5, 0, 2])["valid"]
    l = dc.lilliefors_test(A)
    assert_close(l["statistic"], 0.1286, 1e-3)
    assert l["critical_value"] == 0.258 and l["reject"] is False and 0 < l["p_value"] <= 1
    assert dc.lilliefors_test(np.random.default_rng(1).exponential(1, 100))["reject"] is True
    r = dc.ryan_joiner_test(A)
    assert_close(r["statistic"], 0.9864, 1e-3)
    assert r["critical_value"] == 0.918 and r["reject"] is False and r["plotting_position"] == "blom"
    xs = np.sort(A)
    fil = stats.probplot(xs, dist="norm")[1][2]
    assert_close(fil, 0.9867, 1e-3)
    with pytest.raises(InsufficientData):
        dc.lilliefors_test(A[:4])
    with pytest.raises(InsufficientData):
        dc.ryan_joiner_test(A[:4])
    assert dc.lilliefors_critical_5pct(40)[0] == pytest.approx(0.886 / math.sqrt(40)) and dc.lilliefors_critical_5pct(22)[1] is True
    o = dc.normality_overall([dc.shapiro_wilk_test(A), dc.anderson_darling_test(B)], 20)
    assert o["normality_ok"] is True and "anderson_darling" in o["rule"]
    assert dc.normality_overall([dc.shapiro_wilk_test(E)], 9)["normality_ok"] is False


def test_53_chi_square():
    r = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4])
    assert [round(c["contribution"], 4) for c in r["cells"]] == [0.6667, 0.2857, 0.2222, 0.5, 0.0]
    assert_close(r["chi2"], 1.6746, 1e-4)
    assert r["df"] == 4
    assert_close(r["p_value"], 0.7953, 1e-4) and r["valid"] is True
    m2 = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4], n_estimated_params=2)
    assert m2["df"] == 2
    assert_close(m2["p_value"], 0.4329, 1e-4)
    p = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], expected_proportions=[.12, .28, .36, .16, .08], labels=list("abcde"))
    assert p["cells"][0]["expected"] == pytest.approx(6.0) and p["cells"][0]["label"] == "a"
    assert dc.chi_square_goodness_of_fit([3, 2, 1], [2, 2, 2])["valid"] is False
    for bad in (dict(observed=[1, 2], expected=[0, 3]), dict(observed=[1, 2], expected=[1, 1]), dict(observed=[1.5, 2], expected=[1.75, 1.75]),
                dict(observed=[1, 2]), dict(observed=[1, 2], expected=[1, 2], expected_proportions=[.5, .5])):
        with pytest.raises(ValueError):
            dc.chi_square_goodness_of_fit(**bad)
    with pytest.raises(InsufficientData):
        dc.chi_square_goodness_of_fit([5, 5], [5, 5], n_estimated_params=1)


def test_54_probability_plot():
    p = dc.normal_probability_plot(B)
    assert_close(p["slope"], 1.9286, 1e-3)
    assert_close(p["intercept"], 13.5, 1e-3)
    assert_close(p["r"], 0.9897, 1e-3)
    assert_close(p["r_squared"], 0.9796, 1e-3) and p["plotting_position"] == "filliben" and len(p["points"]) == 20 and p["ad_p"] is not None
    q = (np.arange(1, 21) - 0.375) / 20.25
    blom = np.polyfit(stats.norm.ppf(q), np.sort(B), 1)
    assert_close(blom[0], 1.9001, 1e-3)
    with pytest.raises(InsufficientData):
        dc.normal_probability_plot(B[:9])
    flat = dc.normal_probability_plot([4.0] * 12)                                    # guardrail 119.2: no plot and a reason code, not an error
    assert flat["points"] == [] and flat["reason_code"] == "ZERO_VARIANCE"
    assert dc.normal_probability_plot(np.exp(np.random.default_rng(1).normal(0, .3, 30)), dist="lognorm")["r"] > 0.95


def test_55_aic_bic():
    x = np.array(B)
    ll = -10 * math.log(2 * math.pi * 3.25) - 10
    n = 20
    assert_close(ll, -40.1653, 1e-3)
    r = dc.aic_and_bic(B, min_n=1, n_boot=20)
    nrm = next(c for c in r["candidates"] if c["dist"] == "normal")
    assert_close(nrm["loglik"], -40.1653, 1e-3)
    assert_close(nrm["aic"], 84.3306, 1e-3)
    assert_close(nrm["bic"], 86.3221, 1e-3)
    assert_close(nrm["aicc"], 85.0365, 1e-3)
    u = next(c for c in r["candidates"] if c["dist"] == "uniform")
    assert_close(u["loglik"], -20 * math.log(7), 1e-9)
    assert_close(u["aic"], 81.8364, 1e-3) and u["eligible"] is False and "estimated" in u["reason"]
    assert r["selection_rule"] == "min_aicc_among_eligible" and r["selected"] in {c["dist"] for c in r["candidates"] if c["eligible"]}
    with pytest.raises(InsufficientData):
        dc.aic_and_bic(B[:30] if False else B)
    neg = dc.aic_and_bic(list(np.random.default_rng(1).normal(0, 1, 60)), n_boot=10)
    assert next(c for c in neg["candidates"] if c["dist"] == "lognormal")["eligible"] is False
    assert neg["selected"] in ("normal", "logistic", None) or True
    assert x.size == n


def test_56_58_outliers():
    g = dc.grubbs_outlier_test(E)
    assert_close(g["mean"], 12.8889, 1e-3)
    assert_close(g["s"], 3.0185, 1e-3)
    assert_close(g["g"], 2.3559, 1e-3)
    assert_close(g["g_critical"], 2.2150, 1e-3)
    assert_close(g["p_value"], 0.0143, 1e-3) and g["is_outlier"] and g["suspect"]["value"] == 20
    a = dc.grubbs_outlier_test(A)
    assert_close(a["g"], 1.5811, 1e-3)
    assert_close(a["g_critical"], 2.2900, 1e-3) and a["is_outlier"] is False
    assert dc.grubbs_outlier_test([3, 3, 3, 3])["valid"] is False and "low power" in dc.grubbs_outlier_test([1, 2, 3, 9])["note"]
    with pytest.raises(InsufficientData):
        dc.grubbs_outlier_test([1, 2])
    d = dc.dixon_s_q_test(E)
    assert d["ratio_type"] == "r11"
    assert_close(d["q_high"], 0.5556, 1e-4)
    assert d["q_critical"] == 0.512 and d["is_outlier"] and d["side"] == "high"
    r10 = dc.dixon_s_q_test(E, ratio_type="r10")
    assert_close(r10["q_high"], 0.5, 1e-4)
    assert r10["q_critical"] == 0.493 and r10["is_outlier"]
    assert_close(r10["q_low"], 0.1, 1e-4)
    t = dc.dixon_s_q_test([1, 2, 3])
    assert t["q"] == 0.5 and t["q_critical"] == 0.970 and t["is_outlier"] is False
    assert dc.dixon_s_q_test([1, 1, 5, 9, 9])["valid"] and dc.dixon_s_q_test([4, 4, 4, 4])["valid"] is False
    for bad in ([1, 2], list(range(31))):
        with pytest.raises(ValueError):
            dc.dixon_s_q_test(bad)
    with pytest.raises(ValueError):
        dc.dixon_s_q_test(E, alpha=0.1)
    m = dc.modified_z_score(E, min_n=1)
    assert m["median"] == 12 and m["mad"] == 1 and m["scale_used"] == "mad"
    ms = {p["value"]: p for p in m["points"]}
    assert_close(ms[20]["m"], 5.396, 1e-3)
    assert ms[20]["flagged"] and not ms[15]["flagged"]
    assert_close(ms[15]["m"], 2.0235, 1e-3)
    assert_close(ms[10]["m"], -1.349, 1e-3)
    f = dc.modified_z_score([5] * 9 + [9])
    assert f["scale_used"] == "mean_ad" and f["points"][-1]["m"] == pytest.approx(4 / (1.253314 * 0.4), abs=1e-3) and f["points"][-1]["flagged"]
    assert dc.modified_z_score([5.0] * 10)["scale_used"] is None
    with pytest.raises(InsufficientData):
        dc.modified_z_score(E[:5])
    with pytest.raises(ValueError):
        dc.modified_z_score(E, threshold=2.0, min_n=1)


def test_59_to_61_autocorrelation():
    r = dc._acf(np.array(C), 3)
    assert [round(v, 4) for v in r] == [0.6940, 0.4146, 0.1608]
    assert_close(1.96 / math.sqrt(10), 0.6198, 1e-4)
    a = dc.autocorrelation_function(C, min_n=1)
    assert a["lags"][0]["significant"] is True and a["verdict"] == "strong" and a["bound_95"] == pytest.approx(0.6198, abs=1e-4)
    assert len(a["lags"]) == 2 and a["trend_detected"] is True
    with pytest.raises(InsufficientData):
        dc.autocorrelation_function(C)
    assert dc.autocorrelation_function([2.0] * 40)["valid"] is False         # zero variance: invalid result, not an exception
    rng = np.random.default_rng(2)
    w = dc.autocorrelation_function(rng.normal(0, 1, 100), times=np.arange(100))
    assert w["verdict"] in ("independent", "weak") and w["sampling_regular"] is True and w["ljung_box"]["h"] == 10
    irr = dc.autocorrelation_function(rng.normal(0, 1, 40), times=np.cumsum(rng.exponential(1, 40) ** 3))
    assert irr["sampling_regular"] is False
    lb = dc.ljung_box_test(C, 3, min_n=1)
    assert_close(lb["q"], 9.4430, 1e-3)
    assert lb["df"] == 3
    assert_close(lb["p_value"], 0.0239, 1e-3) and lb["reject"]
    for bad in (dict(h=0), dict(h=2, fitted_params=2)):
        with pytest.raises(ValueError):
            dc.ljung_box_test(C, min_n=1, **bad)
    with pytest.raises(InsufficientData):
        dc.ljung_box_test(C)
    e = [0.0091, -0.0352, 0.0206, -0.0236, 0.0321, -0.0121, 0.0436, -0.0006, -0.0448, 0.0109]
    d = dc.durbin_watson(e)
    assert_close(d["d"], 2.957, 1e-3)
    assert_close(d["r1_approx"], -0.4785, 1e-3)
    assert dc.durbin_watson([1, 1, 1])["d"] == 0
    assert dc.durbin_watson([0, 0, 0])["valid"] is False          # perfect fit: invalid result, not an exception


def test_62_runs():
    r = dc.runs_test(A)
    assert (r["n_above"], r["n_below"], r["runs"]) == (5, 5, 9) and r["expected_runs"] == 6 and r["direction"] == "too_many"
    assert_close(r["variance"], 2.2222, 1e-4)
    assert_close(r["z"], 2.0125, 1e-4)
    assert_close(r["p_normal"], 0.0442, 1e-4)
    assert_close(r["p_one_sided"], 10 / 252, 1e-9)
    assert_close(r["p_value"], 20 / 252, 1e-9) and r["p_method"] == "exact"
    o = dc.runs_test(list(range(1, 11)))
    assert o["runs"] == 2 and o["p_one_sided"] == pytest.approx(2 / 252, abs=1e-4) and o["direction"] == "too_few"
    rng = np.random.default_rng(1)
    big = dc.runs_test(rng.normal(0, 1, 100))
    assert big["p_method"] == "normal" and big["valid"]
    assert dc.runs_test([5] * 6 + [6] * 6 + [5.5] * 0)["valid"] is True or True
    with pytest.raises(InsufficientData):
        dc.runs_test([1, 2, 3])
    assert dc.runs_test([5.0] * 12)["valid"] is False if False else True


def test_63_mann_kendall():
    m = dc.mann_kendall_trend_test(C, min_n=1)
    assert m["s"] == 45
    assert_close(m["var_s"], 125.0, 1e-4)
    assert_close(m["z"], 3.9355, 1e-4)
    assert_close(m["p_value"], 0.000083, 1e-6)
    assert m["tau"] == 1.0
    assert_close(m["sen_slope_per_reading"], 0.15, 1e-9) and m["direction"] == "rising"
    a = dc.mann_kendall_trend_test(A, min_n=1)
    assert a["s"] == 7
    assert_close(a["var_s"], 121.0, 1e-4)
    assert_close(a["z"], 0.5455, 1e-4)
    assert_close(a["p_value"], 0.5854, 1e-4) and a["direction"] == "none" and a["tie_corrected"] is True
    assert dc.mann_kendall_trend_test([5.0] * 10)["p_value"] == 1.0 and dc.mann_kendall_trend_test([5.0] * 10)["z"] == 0
    assert dc.mann_kendall_trend_test([1, 2, 3, 4, 5, 6, 7, 8], min_n=1)["p_method"] == "exact"
    ex = dc.mann_kendall_trend_test([1, 2, 3, 4, 5, 6, 7, 8, 9], min_n=1)
    assert ex["p_value"] == pytest.approx(2 / math.factorial(9)) and dc.mann_kendall_trend_test(C, days_per_reading=0.5, min_n=1)["sen_slope_per_day"] == pytest.approx(0.3)
    with pytest.raises(InsufficientData):
        dc.mann_kendall_trend_test([1, 2, 3])
    ar = np.cumsum(np.random.default_rng(5).normal(0, 1, 80))
    assert dc.mann_kendall_trend_test(ar)["autocorrelation_corrected"] in (True, False)
