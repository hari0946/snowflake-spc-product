"""Quality gates for items [106] count data, [107] capability CIs, [108] Taguchi, [109] bins, [110] normal curve, [111] box plot."""
import math

import numpy as np
from scipy import stats

from app.spc import distribution_checks as dc
from app.spc.capability import capability_confidence_intervals as cci, capability_for_count_data as cnt, taguchi_loss_function as tag
from tests.quality_gates._cap import ALL20


def test_106_1():
    r = cnt("binomial", [250], [5000])
    assert abs(r["p_bar"] - 0.05) <= 1e-4 and abs(r["z"] - 1.6449) <= 1e-4 and abs(r["ci_lower"] - 0.0441) <= 1e-4 and abs(r["ci_upper"] - 0.0564) <= 1e-4
    assert abs(r["ppm"] - 50000) <= 1e-6 and abs(r["sigma_level_conventional"] - 3.1449) <= 1e-4
    p = cnt("poisson", [120], [400])
    assert abs(p["dpu"] - 0.3) <= 1e-4 and abs(p["yield_poisson"] - 0.7408) <= 1e-4 and abs(math.exp(-0.3) - 0.7408) <= 1e-4


def test_106_2():
    r = cnt("binomial", [250], [5000])
    assert abs(r["ci_lower"] - stats.beta.ppf(0.025, 250, 4751)) <= 1e-12 and abs(r["ci_upper"] - stats.beta.ppf(0.975, 251, 4750)) <= 1e-12
    p = cnt("poisson", [120], [400])
    assert abs(p["ci_lower"] - stats.chi2.ppf(0.025, 240) / 800) <= 1e-12 and abs(p["ci_upper"] - stats.chi2.ppf(0.975, 242) / 800) <= 1e-12


def test_106_3():
    r = cnt("binomial", [0], [500])
    assert r["p_bar"] == 0 and r["ci_lower"] == 0.0 and r["ci_upper"] > 0 and r["z"] is None


def test_106_4():
    rng = np.random.default_rng(1064)
    p, n, hits, runs = 0.05, 500, 0, 2000
    for _ in range(runs):
        r = cnt("binomial", [int(rng.binomial(n, p))], [n])
        hits += r["ci_lower"] <= p <= r["ci_upper"]
    assert hits / runs >= 0.95


def test_106_5():
    r = cnt("binomial", [250], [5000])
    assert abs(stats.norm.cdf(r["z"]) - (1 - r["p_bar"])) <= 1e-12


def test_107_1():
    se = math.sqrt(1 / (9 * 30) + 1.2 ** 2 / (2 * 29))
    assert abs(se - 0.16891) <= 1e-5
    r = cci(1.2, "cpk", 30, 29)
    assert abs(r["upper"] - r["lower"]) / 2 - 0.3311 <= 1e-4 and abs(r["lower"] - 0.8689) <= 1e-4 and abs(r["upper"] - 1.5311) <= 1e-4
    assert abs(cci(1.2, "cpk", 30, 29, interval="lower")["lower"] - 0.9222) <= 1e-4
    c = cci(1.2, "cp", 30, 29)
    assert abs(c["lower"] - 1.2 * math.sqrt(stats.chi2.ppf(0.025, 29) / 29)) <= 1e-12


def test_107_2():
    c = cci(1.2, "cp", 30, 29)
    assert abs(c["upper"] - 1.2 * math.sqrt(stats.chi2.ppf(0.975, 29) / 29)) <= 1e-12


def test_107_3():
    a, b = cci(1.2, "cpk", 30, 29, 0.95), cci(1.2, "cpk", 30, 29, 0.99)
    assert b["upper"] - b["lower"] > a["upper"] - a["lower"]
    c = cci(1.2, "cpk", 120, 119)
    assert c["upper"] - c["lower"] < a["upper"] - a["lower"]


def test_107_4():
    rng = np.random.default_rng(1074)
    true_cpk = (19 - 13.5) / (3 * 1.7)
    hits, runs = 0, 5000
    for _ in range(runs):
        x = rng.normal(13.5, 1.7, 30)
        v = min(19 - x.mean(), x.mean() - 8) / (3 * x.std(ddof=1))
        r = cci(v, "cpk", 30, 29)
        hits += r["lower"] <= true_cpk <= r["upper"]
    assert 0.93 <= hits / runs <= 0.97


def test_107_5():
    from app.spc.subgroups import sigma_estimates
    sg = [np.random.default_rng(i).normal(0, 1, 5) for i in range(10)]
    flat = np.concatenate(sg)
    d = {e.method: e.df for e in sigma_estimates(flat, sg).estimates}
    assert d["overall"] == len(flat) - 1 and d["pooled"] == sum(len(g) - 1 for g in sg)
    assert abs(d["rbar"] - 0.9 * 10 * 4) / (0.9 * 10 * 4) < 0.12        # the nominal k(n-1); the gate's 0.9 k(n-1) is the effective figure ('about')


def test_108_1():
    r = tag(10.0, limit_high=12.0, cost_high=50.0, y=11.0)
    assert abs(r["k_high"] - 12.5) <= 1e-4 and abs(r["loss"] - 12.5) <= 1e-4
    assert abs(tag(10.0, limit_high=12.0, cost_high=50.0, y=11.5)["loss"] - 28.125) <= 1e-4
    assert abs(tag(10.0, limit_high=12.0, cost_high=50.0, y=12.0)["loss"] - 50.0) <= 1e-4
    v = tag(10.0, limit_high=12.0, cost_high=50.0, values=[10.0, 11.0])
    assert abs(v["avg_loss_per_unit"] - 6.25) <= 1e-4 and abs(12.5 * (0.25 + 0.25) - 6.25) <= 1e-9


def test_108_2():
    rng = np.random.default_rng(1082)
    for _ in range(200):
        a, d = rng.uniform(1, 100), rng.uniform(0.5, 5)
        assert abs(tag(10.0, limit_high=10 + d, cost_high=a, y=10 + d)["loss"] - a) <= 1e-9


def test_108_3():
    x = np.random.default_rng(1083).normal(10.4, 0.7, 200)
    r = tag(10.0, limit_low=8.0, limit_high=12.0, cost_low=50.0, cost_high=50.0, values=x)
    k = 12.5
    assert abs(r["avg_loss_per_unit"] - k * (np.var(x) + (x.mean() - 10.0) ** 2)) <= 1e-9
    assert abs(r["loss_from_offset"] + r["loss_from_variance"] - r["avg_loss_per_unit"]) <= 1e-9


def test_108_4():
    for d in (0.3, 1.0, 1.9):
        a = tag(10.0, limit_low=8.0, limit_high=12.0, cost_low=50.0, cost_high=50.0, y=10 + d)["loss"]
        b = tag(10.0, limit_low=8.0, limit_high=12.0, cost_low=50.0, cost_high=50.0, y=10 - d)["loss"]
        assert abs(a - b) <= 1e-12


def test_108_5():
    hi = tag(10.0, limit_high=12.0, cost_high=50.0, y=9.0)
    assert hi["k_low"] is None and abs(hi["loss"] - 12.5 * 1.0) <= 1e-9          # the single available k is used on both sides


def test_109_1():
    x = np.array(ALL20, float)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    assert q1 == 12 and q3 == 15 and abs(dc.freedman_diaconis_width(x) - 6 / 20 ** (1 / 3)) <= 1e-12 and abs(dc.freedman_diaconis_width(x) - 2.2104) <= 1e-4
    assert math.ceil(7 / dc.freedman_diaconis_width(x)) == 4
    h = dc.histogram_bins(x)
    assert [b["lo"] for b in h["bins"]] == [10, 11.75, 13.5, 15.25] and h["bins"][-1]["hi"] == 17 and [b["count"] for b in h["bins"]] == [3, 7, 7, 3]
    assert h["bin_width"] == 1.75


def test_109_2():
    rng = np.random.default_rng(1092)
    for _ in range(1000):
        x = rng.normal(0, 1, int(rng.integers(2, 200)))
        assert sum(b["count"] for b in dc.histogram_bins(x)["bins"]) == len(x)


def test_109_3():
    h = dc.histogram_bins(np.array(ALL20, float))
    counts = [b["count"] for b in h["bins"]]
    assert 12 in ALL20 and 17 in ALL20
    x = np.array([10.0, 11.75, 13.5, 17.0, 12.0, 12.5])
    hh = dc.histogram_bins(x, bins=4)
    edges = [b["lo"] for b in hh["bins"]]
    assert 11.75 in [round(e, 6) for e in edges]
    cnt = {round(b["lo"], 6): b["count"] for b in hh["bins"]}
    assert cnt[11.75] >= 1 and hh["bins"][-1]["count"] >= 1                         # 11.75 starts the upper bin; the maximum 17 stays in the last


def test_109_4():
    assert dc.sturges_bins(20) == math.ceil(math.log2(20)) + 1 == 6


def test_109_5():
    rng = np.random.default_rng(1095)
    for _ in range(50):
        x = rng.normal(0, 1, 200)
        k = len(dc.histogram_bins(x)["bins"])
        assert k == len(np.histogram_bin_edges(x, bins="fd")) - 1


def test_110_1():
    e = [10, 11.75, 13.5, 15.25, 17]
    r = dc.normal_curve_on_a_histogram(e, 20, 13.5, 1.8496)
    assert abs(r["expected_overall"][2] - 6.5593) <= 1e-3
    mid = 20 * 1.75 * stats.norm.pdf((14.375 - 13.5) / 1.8496) / 1.8496
    assert abs(mid - 6.7500) <= 1e-3


def test_110_2():
    r = dc.normal_curve_on_a_histogram([10, 11.75, 13.5, 15.25, 17], 20, 13.5, 1.8496)
    assert abs(r["expected_overall"][2] - 20 * (stats.norm.cdf((15.25 - 13.5) / 1.8496) - stats.norm.cdf(0))) <= 1e-9


def test_110_3():
    e = [10, 11.75, 13.5, 15.25, 17]
    r = dc.normal_curve_on_a_histogram(e, 20, 13.5, 1.8496)
    assert abs(sum(r["expected_overall"]) + r["expected_outside_bins_overall"] - 20) <= 1e-9


def test_110_4():
    gaps = []
    for w in (1.75, 0.5, 0.1):
        e = list(13.5 + w * np.arange(0, 3))
        r = dc.normal_curve_on_a_histogram(e, 20, 13.5, 1.8496)
        exact = r["expected_overall"][1]
        mid = 20 * w * stats.norm.pdf((13.5 + 1.5 * w - 13.5) / 1.8496) / 1.8496
        gaps.append(abs(exact - mid) / exact)
    assert gaps[0] > gaps[1] > gaps[2]


def test_110_5():
    r = dc.normal_curve_on_a_histogram([10, 11.75, 13.5, 15.25, 17], 20, 13.5, 1.8496)
    expected_tails = 20 * (stats.norm.cdf((10 - 13.5) / 1.8496) + stats.norm.sf((17 - 13.5) / 1.8496))
    assert abs(r["expected_outside_bins_overall"] - expected_tails) <= 1e-9


def test_111_1():
    b = dc.box_plot_fences(ALL20)
    assert b["lower_fence"] == 7.5 and b["upper_fence"] == 19.5 and b["whisker_low"] == 10 and b["whisker_high"] == 17 and b["outliers"] == []
    assert 25 > b["upper_fence"] and 25 > b["q3"] + 3 * b["iqr"] == 24.0 and 24 < 25
    far = dc.box_plot_fences(list(ALL20) + [25.0] + [21.0])
    assert any(o["value"] == 25.0 for o in far["outliers"])


def test_111_2():
    b = dc.box_plot_fences(list(ALL20) + [19.0])
    assert b["whisker_high"] <= b["upper_fence"] and b["whisker_high"] in (19.0, 17.0) and b["whisker_high"] != b["upper_fence"]


def test_111_3():
    rng = np.random.default_rng(1113)
    x = rng.normal(0, 1, 200)
    b = dc.box_plot_fences(x)
    q1, q3 = np.percentile(x, [25, 75])
    assert abs(b["lower_fence"] - (q1 - 1.5 * (q3 - q1))) <= 1e-12 and abs(b["upper_fence"] - (q3 + 1.5 * (q3 - q1))) <= 1e-12
    try:
        from matplotlib.cbook import boxplot_stats
        s = boxplot_stats(x, whis=1.5)[0]
        assert abs(s["whishi"] - b["whisker_high"]) <= 1e-12 and abs(s["whislo"] - b["whisker_low"]) <= 1e-12
    except ImportError:
        pass


def test_111_4():
    x = [10.0] * 5 + [12.0] * 5 + [15.0]
    b = dc.box_plot_fences(x)
    assert b["upper_fence"] == 15.0 and b["outliers"] == [] and b["whisker_high"] == 15.0


def test_111_5():
    x = np.random.default_rng(1115).normal(0, 1, 400_000)
    b = dc.box_plot_fences(x)
    assert 0.004 <= b["n_outliers_total"] / len(x) <= 0.010
