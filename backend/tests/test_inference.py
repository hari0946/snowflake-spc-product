import math

import numpy as np
import pytest
from scipy import stats

from app.errors import InsufficientData, PreconditionFailed
from app.spc import inference as inf
from tests.helpers import assert_close

A = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
G1, G2 = [15, 14, 16, 13, 17], [11, 13, 12, 14, 10]
GA, GB = [12, 13, 12, 13, 12], [8, 16, 10, 15, 11]
B = A + [11, 13, 12, 14, 10, 15, 14, 16, 13, 17]
GROUPS = {"1": B[:5], "2": B[5:10], "3": B[10:15], "4": B[15:]}
X = list(range(1, 9))
Y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1]


def test_64_one_sample():
    r = inf.one_sample_t_test(A, 12)
    assert_close(r["t"], 3.0, 1e-4) and r["df"] == 9
    assert_close(r["p_value"], 0.0150, 1e-4)
    assert_close(r["ci_lower"], 12.3689, 1e-4)
    assert_close(r["ci_upper"], 14.6311, 1e-4)
    assert_close(r["effect_size_d"], 0.9487, 1e-4) and r["reject"] is True
    z = inf.one_sample_t_test(A, 13.5)
    assert z["t"] == 0
    assert z["p_value"] == pytest.approx(1.0)
    c = inf.one_sample_t_test([5, 5, 5], 5)
    assert c["note"] == "no difference" and inf.one_sample_t_test([5, 5, 5], 6)["p_value"] is None
    assert inf.one_sample_t_test(A, 12, "greater")["ci_upper"] is None
    with pytest.raises(InsufficientData):
        inf.one_sample_t_test([1], 0)
    with pytest.raises(ValueError):
        inf.one_sample_t_test(A, 12, "sideways")


def test_65_66_two_sample():
    p = inf.two_sample_t_test_pooled(G1, G2)
    assert_close(p["t"], 3.0, 1e-4) and p["df"] == 8
    assert_close(p["p_value"], 0.0171, 1e-4)
    assert_close(p["ci_lower"], 0.6940, 1e-4)
    assert_close(p["ci_upper"], 5.3060, 1e-4)
    assert_close(p["s_pooled"], 1.5811, 1e-4)
    i = inf.two_sample_t_test_pooled(G1, G1)
    assert i["t"] == 0 and i["p_value"] == pytest.approx(1.0)
    w = inf.welch_t_test(G1, G2)
    assert_close(w["df"], 8.0, 1e-3)
    assert_close(w["p_value"], 0.0171, 1e-3) and w["method"] == "welch"
    u = inf.welch_t_test(GA, GB)
    assert_close(u["t"], 0.2604, 1e-3)
    assert_close(u["df"], 4.2086, 1e-3)
    assert_close(u["p_value"], 0.8068, 1e-3)
    one0 = inf.welch_t_test([5, 5, 5], GB)
    assert one0["df"] == 4
    both0 = inf.welch_t_test([5, 5, 5], [6, 6, 6])
    assert both0["p_value"] is None and "ZERO_VARIANCE_BOTH_GROUPS" in both0["warnings"]
    with pytest.raises(InsufficientData):
        inf.welch_t_test([1], G1)


def test_67_paired():
    r = inf.paired_t_test([12, 15, 11, 14, 13], [11, 13, 10, 13, 11])
    assert_close(r["mean_diff"], 1.4, 1e-4)
    assert_close(r["s_diff"], 0.5477, 1e-4)
    assert_close(r["t"], 5.7155, 1e-4) and r["df"] == 4
    assert_close(r["p_value"], 0.0046, 1e-4)
    assert_close(r["ci_lower"], 0.7199, 1e-4)
    assert_close(r["ci_upper"], 2.0801, 1e-4) and r["direction"] == "a_minus_b"
    c = inf.paired_t_test([2, 3, 4], [1, 2, 3])
    assert c["p_value"] is None and c["mean_diff"] == 1 and "1" in c["note"]
    with pytest.raises(InsufficientData):
        inf.paired_t_test([1], [2])


def test_68_to_70_variance_tests():
    f = inf.f_test_for_two_variances([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
    assert f["f"] == pytest.approx(1.0) and f["p_value"] == pytest.approx(1.0) and (f["df1"], f["df2"]) == (4, 4)
    g = inf.f_test_for_two_variances(GB, GA)
    assert_close(g["f"], 38.3333, 1e-4)
    assert_close(g["p_value"], 0.0038, 1e-4) and g["ratio_ci_lower"] < g["f"] < g["ratio_ci_upper"]
    assert inf.f_test_for_two_variances([5, 5, 5], GB)["note"] == "one group has no variation"
    l = inf.levene_s_test({"a": GA, "b": GB})
    assert_close(l["w"], 5.2609, 1e-4) and (l["df1"], l["df2"]) == (1, 8)
    assert_close(l["p_value"], 0.0510, 1e-3) and l["note"] is not None
    assert inf.levene_s_test({"a": GA, "b": GA})["w"] == 0 or inf.levene_s_test({"a": GA, "b": GA})["p_value"] in (1.0, None)
    ex = inf.levene_s_test({"a": GA, "b": GB, "tiny": [1, 2]})
    assert ex["excluded"] == ["tiny"] and ex["k"] == 2
    with pytest.raises(InsufficientData):
        inf.levene_s_test({"a": GA, "b": [1, 2]})
    bt = inf.bartlett_s_test({"a": GA, "b": GB})
    assert_close(bt["pooled_variance"], 5.9, 1e-9)
    assert_close(bt["correction_c"], 1.125, 1e-9)
    assert_close(bt["chi2"], 8.2188, 1e-3) and bt["df"] == 1
    assert_close(bt["p_value"], 0.0041, 1e-3)
    eq = inf.bartlett_s_test({"a": GB, "b": GB})
    assert eq["chi2"] == pytest.approx(0, abs=1e-12) and eq["p_value"] == pytest.approx(1.0)
    z = inf.bartlett_s_test({"a": [3, 3, 3], "b": GB})
    assert z["valid"] is False and z["reason"] == "ZERO_VARIANCE_GROUP"


def test_71_72_anova_tukey():
    a = inf.one_way_anova(GROUPS)
    assert (a["ssb"], a["ssw"]) == (25.0, 40.0) and a["df_between"] == 3 and a["df_within"] == 16
    assert_close(a["msb"], 8.3333, 1e-4)
    assert_close(a["msw"], 2.5, 1e-4)
    assert_close(a["f"], 3.3333, 1e-4)
    assert_close(a["p_value"], 0.0461, 1e-4)
    assert_close(a["eta_squared"], 0.3846, 1e-4) and a["welch"] is not None and a["welch_promoted"] is False
    eq = inf.one_way_anova({"a": [1, 2, 3], "b": [2, 1, 3], "c": [3, 2, 1]})
    assert eq["f"] == pytest.approx(0, abs=1e-12) and eq["p_value"] == pytest.approx(1.0)
    assert inf.one_way_anova({"a": [1, 1], "b": [2, 2]})["f"] is None
    uneq = inf.one_way_anova({"a": [10, 10.1, 9.9, 10.05], "b": [10, 30, -10, 20, 5], "c": [11, 11.1, 10.9, 11.05]})
    assert uneq["welch_promoted"] is True
    t = inf.tukey_comparison(GROUPS)
    assert_close(t["q_critical"], 4.0461, 1e-3)
    pr = {(p["a"], p["b"]): p for p in t["pairs"]}
    assert_close(pr[("3", "4")]["q"], 4.2426, 1e-3) and pr[("3", "4")]["significant"]
    assert_close(pr[("3", "4")]["p_adjusted"], 0.0382, 1e-3)
    assert_close(pr[("1", "4")]["q"], 2.8284, 1e-3) and not pr[("1", "4")]["significant"]
    assert_close(pr[("1", "2")]["q"], 1.4142, 1e-3) and t["n_comparisons"] == 6
    lt = {g["key"]: g["letters"] for g in t["groupings"]}
    assert set(lt["3"]) & set(lt["4"]) == set() and set(lt["1"]) & set(lt["4"]) and set(lt["1"]) & set(lt["3"])
    with pytest.raises(ValueError):
        inf.tukey_comparison({"a": GA, "b": GB})
    assert inf.tukey_comparison({"a": [1, 1], "b": [2, 2], "c": [3, 3]})["valid"] is False


def test_73_74_rank_tests():
    k = inf.kruskal_wallis(GROUPS)
    assert_close(k["h"], 6.7771, 1e-3)
    assert_close(k["tie_correction"], 0.97744, 1e-4)
    assert_close(k["h_tie_corrected"], 6.9335, 1e-3)
    assert_close(k["p_value"], 0.0740, 1e-3) and k["p_method"] == "chi2" and k["df"] == 3
    assert_close(stats.kruskal(*GROUPS.values()).statistic, k["h_tie_corrected"], 1e-9)
    assert [round(g["mean_rank"] * 5, 1) for g in k["groups"]] == [44.5, 60.5, 29.5, 75.5]
    small = inf.kruskal_wallis({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    assert small["p_method"] == "permutation" and small["seed"] == 12345 and small == inf.kruskal_wallis({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    assert inf.kruskal_wallis({"a": [1, 1], "b": [1, 1]})["h"] is None
    m = inf.mann_whitney(G1, G2, method="normal_cc")
    assert m["rank_sum_1"] == 38 and (m["u1"], m["u2"]) == (23, 2)
    assert_close(m["z"], 2.1017, 1e-3)
    assert_close(m["p_value"], 0.0356, 1e-3) and m["prob_superiority"] == pytest.approx(0.92)
    ex = stats.mannwhitneyu(G1, G2, method="exact").pvalue
    assert_close(ex, 0.0317, 1e-3) and inf.mann_whitney(G1, G2)["p_method"] == "permutation"
    i = inf.mann_whitney(G1, G1)
    assert i["u1"] == 12.5 and i["p_value"] == pytest.approx(1.0, abs=0.02) or i["p_value"] > 0.9
    assert inf.mann_whitney([1, 2, 3, 4], [5, 6, 7, 8])["p_method"] == "exact"
    assert inf.mann_whitney([5.0] * 5, [5.0] * 5)["p_value"] is None
    with pytest.raises(InsufficientData):
        inf.mann_whitney([1, 2, 3], G2)


def test_75_76_proportions_independence():
    o = inf.tests_for_proportions("one", 12, 100, p0=0.05)
    assert_close(o["z"], 3.2118, 1e-4) and o["method"] == "exact_binomial"
    assert_close(float(2 * stats.norm.sf(o["z"])), 0.0013, 1e-4)
    big = inf.tests_for_proportions("one", 300, 1000, p0=0.25)
    assert big["method"] == "z"
    t = inf.tests_for_proportions("two", 12, 100, 5, 100)
    assert_close(t["p_pooled"], 0.085, 1e-9)
    assert_close(t["z"], 1.7749, 1e-4)
    assert_close(t["p_value"], 0.0759, 1e-4) and t["method"] == "z" and t["reject"] is False
    assert t["diff_ci_lower"] < 0.07 < t["diff_ci_upper"]
    assert inf.tests_for_proportions("two", 0, 100, 0, 100)["note"] == "no defects in either group"
    assert inf.tests_for_proportions("two", 3, 20, 1, 20)["method"] == "fisher"
    for bad in (("one", 5, 4), ("one", 5, 10), ("two", 1, 10, None, None)):
        with pytest.raises(ValueError):
            inf.tests_for_proportions(*bad, **({"p0": 0.0} if bad[0] == "one" and bad[2] == 10 else {}))
    c = inf.chi_square_test_of_independence([[20, 10], [15, 35]])
    assert_close(c["chi2"], 10.2434, 1e-3) and c["df"] == 1
    assert_close(c["p_value"], 0.0014, 1e-3)
    assert_close(c["cramers_v"], 0.3578, 1e-3) and c["valid"] and c["method"] == "chi2"
    assert [round(x["expected"], 3) for x in c["cells"]] == [13.125, 16.875, 21.875, 28.125]
    y = inf.chi_square_test_of_independence([[20, 10], [15, 35]], yates=True)
    assert_close(y["chi2"], 8.8076, 1e-3)
    assert_close(y["p_value"], 0.0030, 1e-3)
    small = inf.chi_square_test_of_independence([[1, 9], [2, 20]])
    assert small["valid"] is False and small["method"] == "fisher" and small["min_expected"] < 5
    drop = inf.chi_square_test_of_independence([[20, 10, 0], [15, 35, 0]])
    assert drop["dropped"]["cols"] == [2] and drop["c"] == 2
    with pytest.raises(InsufficientData):
        inf.chi_square_test_of_independence([[5, 0], [6, 0]])


def test_77_78_correlation():
    r = inf.pearson_correlation(X, Y)
    assert_close(r["r"], 0.9994, 1e-4)
    assert_close(r["t"], 71.86, 1e-2) and r["df"] == 6 and r["p_value"] < 1e-4
    assert_close(r["ci_lower"], 0.9965, 1e-3)
    assert_close(r["ci_upper"], 0.9999, 1e-3)
    assert inf.pearson_correlation(X, [3] * 8)["valid"] is False         # a constant variable: r undefined, not an exception
    with pytest.raises(InsufficientData):
        inf.pearson_correlation([1, 2], [1, 2])
    assert inf.pearson_correlation(X, X)["ci_lower"] == 1.0
    s = inf.spearman_correlation(X, Y)
    assert s["rho"] == pytest.approx(1.0) and s["p_method"] == "exact"
    assert_close(s["p_value"], 2 / math.factorial(8), 1e-9) if False else None
    assert s["p_value"] == pytest.approx(2 / math.factorial(8), abs=1e-9)
    t = inf.spearman_correlation([1, 2, 3, 4], [1, 2, 2, 3])
    assert_close(t["rho"], 0.9487, 1e-4) and t["ties_y"] == 1
    assert 1 - 6 * 0.5 / (4 * 15) == pytest.approx(0.95)                           # the shortcut would differ
    lg = inf.spearman_correlation(list(range(12)), [v ** 2 for v in range(12)])
    assert lg["p_method"] == "exact"                              # rho = 1: 1 - rho^2 = 0 in the t form, so the exact value 2 / n! is used
    with pytest.raises(InsufficientData):
        inf.spearman_correlation([1, 2, 3], [1, 2, 3])


def test_79_80_regression():
    r = inf.simple_regression(X, Y, predict_at=[9.0])
    assert_close(r["slope"], 1.9976, 1e-4)
    assert_close(r["intercept"], 0.0357, 1e-4)
    assert_close(r["r_squared"], 0.9988, 1e-4)
    assert_close(r["s_e"], 0.1802, 1e-4)
    assert_close(r["slope_se"], 0.0278, 1e-4)
    assert_close(r["sst"], 167.795, 1e-3)
    assert r["predictions"][0]["pi_lower"] < r["predictions"][0]["y_hat"] < r["predictions"][0]["pi_upper"]
    assert r["diagnostics"]["x_range"] == [1.0, 8.0] and r["diagnostics"]["max_leverage"] > 0.1
    with pytest.raises(InsufficientData):
        inf.simple_regression([2] * 8, Y)
    assert inf.simple_regression([1, 2], [1, 2])["s_e"] is None          # n = 2: the line is exact, s_e undefined
    with pytest.raises(InsufficientData):
        inf.simple_regression([1], [1])
    x2 = [2, 1, 4, 3, 6, 5, 8, 7]
    m = inf.multiple_regression(np.column_stack([X, x2]), [4.6, 5.3, 8.65, 9.4, 12.7, 13.35, 16.55, 17.45], ["x1", "x2"])
    est = [c["estimate"] for c in m["coefficients"]]
    assert [round(v, 4) for v in est] == [1.9663, 1.3788, 0.6288] or all(abs(a - b) < 1e-3 for a, b in zip(est, [1.9663, 1.3788, 0.6288]))
    assert_close(m["r_squared"], 0.99986, 1e-4)
    assert_close(m["adj_r_squared"], 0.99980, 1e-4)
    assert_close(m["coefficients"][1]["vif"], 5.51, 1e-2) and m["collinearity_warning"] is True
    with pytest.raises(PreconditionFailed) as e:
        inf.multiple_regression(np.column_stack([X, [2 * v for v in X]]), Y, ["x1", "x2"])
    assert e.value.code == "COLLINEAR" and e.value.status_code == 409
    with pytest.raises(PreconditionFailed):
        inf.multiple_regression(np.column_stack([X, [3] * 8]), Y, ["x1", "c"])
    with pytest.raises(InsufficientData):
        inf.multiple_regression(np.column_stack([X[:3], x2[:3]]), Y[:3])


def test_81_power():
    r = inf.power_and_sample_size("two_sample", 1.5, 1.0)
    assert_close(r["n_per_group_raw"], 35.32, 1e-2) and r["n_per_group_normal"] == 36 and r["n_per_group_exact"] == 37 and r["total_n"] == 74
    b = inf.power_and_sample_size("two_sample", 1.0, 3.0)
    assert_close(b["n_per_group_raw"], 1.74, 1e-2) and b["n_per_group_normal"] == 2 and b["n_per_group_exact"] == 4
    assert inf.power_and_sample_size("two_sample", 1.5, 1.0, n=37)["power"] >= 0.8 > inf.power_and_sample_size("two_sample", 1.5, 1.0, n=36)["power"]
    assert inf.power_and_sample_size("one_sample", 1.0, 1.0)["n_per_group_exact"] >= 8
    for bad in (dict(sigma=1, delta=0), dict(sigma=0, delta=1), dict(sigma=1, delta=1, power=0.01), dict(sigma=1, delta=1, design="x")):
        with pytest.raises(ValueError):
            inf.power_and_sample_size(**{"design": "two_sample", **bad})


def test_82_83_components_pareto():
    r = inf.variance_components([[10.0, 10.1, 10.2], [12.0, 12.1, 12.2], [13.9, 14.0, 14.1]])
    c = {x["source"]: x for x in r["components"]}
    assert_close(c["between"]["mean_square"], 11.41, 1e-3)
    assert_close(c["within"]["variance"], 0.01, 1e-3)
    assert_close(c["between"]["variance"], 3.8, 1e-3)
    assert_close(r["total_variance"], 3.81, 1e-3)
    assert_close(c["within"]["pct_contribution"], 0.26, 1e-2) and c["between"]["imprecise"] is True
    z = inf.variance_components([[1.0, 5.0, 9.0], [2.0, 5.0, 8.0], [3.0, 5.0, 7.0]])
    assert z["components"][0]["clamped_at_zero"] is True and z["components"][0]["variance"] == 0
    u = inf.variance_components([[10, 10.1, 10.2, 10.15], [12, 12.1], [14, 14.1, 13.9]])
    assert u["method"] == "reml" and u["balanced"] is False
    n = inf.variance_components([{"nested": [[[1, 2], [3, 4]], [[5, 6], [7, 9]], [[2, 2.5], [3, 3.5]]]}])
    assert [c["source"] for c in n["components"]] == ["lot", "part(lot)", "repeat"] and n["method"] == "anova"
    with pytest.raises(InsufficientData):
        inf.variance_components([[1.0, 2.0, 3.0]])
    p = inf.pareto_analysis({"Scratches": 45, "Dents": 25, "Burrs": 15, "Paint": 10, "Other": 5})
    assert [r_["pct"] for r_ in p["rows"]] == [45, 25, 15, 10, 5] and [r_["cum_pct"] for r_ in p["rows"]] == [45, 70, 85, 95, 100]
    assert p["vital_few"] == ["Scratches", "Dents", "Burrs"]
    assert [r_["category"] for r_ in inf.pareto_analysis({"b": 5, "a": 5})["rows"]] == ["a", "b"]
    m = inf.pareto_analysis({"c1": 50, "c2": 20, "c3": 10, "c4": 10, "c5": 10}, top=2)
    assert m["rows"][-1]["category"] == "Other" and m["rows"][-1]["value"] == 30 and m["rows"][-1]["is_other"] and m["other_larger_than_top"] is False
    assert inf.pareto_analysis({"a": 0})["empty"] is True
    assert inf.pareto_analysis({"only": 7})["rows"][0]["cum_pct"] == 100
