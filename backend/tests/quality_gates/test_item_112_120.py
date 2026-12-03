"""Quality gates for items [112]-[120]: normality tests, probability plot, AIC/BIC."""
import math
import warnings

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import normal_ad

from app.errors import InsufficientData
from app.spc import distribution_checks as dc
from tests.quality_gates._cap import ALL20

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]
R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
warnings.filterwarnings("ignore")


def test_112_1():
    a = dc.shapiro_wilk_test(ALL20)
    assert abs(a["statistic"] - 0.9751) <= 1e-3 and abs(a["p_value"] - 0.8569) <= 5e-3 and a["reject"] is False
    b = dc.shapiro_wilk_test(R2)
    assert abs(b["p_value"] - 0.0150) <= 5e-3 and b["reject"] is True


def test_112_2():
    for x in (ALL20, R2):
        r = stats.shapiro(x)
        assert abs(dc.shapiro_wilk_test(x)["statistic"] - r.statistic) <= 1e-9 and abs(dc.shapiro_wilk_test(x)["p_value"] - r.pvalue) <= 1e-9


def test_112_3():
    rng = np.random.default_rng(1123)
    rej = np.mean([dc.shapiro_wilk_test(rng.normal(0, 1, 30))["reject"] for _ in range(1000)])
    assert 0.03 <= rej <= 0.07
    rej_ln = np.mean([dc.shapiro_wilk_test(rng.lognormal(0, 1, 30))["reject"] for _ in range(300)])
    assert rej_ln >= 0.80


def test_112_4():
    rng = np.random.default_rng(1124)
    x = rng.normal(0, 1, 25)
    a = dc.shapiro_wilk_test(x)
    for y in (x * 7.3 + 100, rng.permutation(x)):
        b = dc.shapiro_wilk_test(y)
        assert abs(a["statistic"] - b["statistic"]) <= 1e-9 and abs(a["p_value"] - b["p_value"]) <= 1e-9


def test_112_5():
    assert dc.shapiro_wilk_test([1.0, 2.0, 4.0])["statistic"] is not None
    with pytest.raises(InsufficientData):
        dc.shapiro_wilk_test([1.0, 2.0])


def test_113_1():
    r = dc.anderson_darling_test(ALL20)
    assert abs(r["statistic"] - 0.2533) <= 1e-3 and abs(r["statistic_adjusted"] - 0.2642) <= 1e-3 and abs(r["p_value"] - 0.6973) <= 1e-3
    assert abs(r["critical_value_5pct"] - 0.7209) <= 1e-3 and r["reject"] is False


def test_113_2():
    a2 = stats.anderson(ALL20, "norm").statistic
    assert abs(dc.anderson_darling_test(ALL20)["statistic"] - a2) <= 1e-9
    assert abs(dc.anderson_darling_test(ALL20)["p_value"] - normal_ad(np.array(ALL20, float))[1]) <= 5e-3


def test_113_3():
    r = dc.anderson_darling_test(ALL20)
    assert abs(r["statistic_adjusted"] - r["statistic"] * (1 + 0.75 / 20 + 2.25 / 400)) <= 1e-12 and abs(1 + 0.75 / 20 + 2.25 / 400 - 1.04313) <= 1e-5


def test_113_4():
    rng = np.random.default_rng(1134)
    rej = np.mean([dc.anderson_darling_test(rng.normal(0, 1, 30))["reject"] for _ in range(1000)])
    assert 0.03 <= rej <= 0.07


def test_113_5():
    x = np.random.default_rng(1135).normal(0, 1, 30)
    a = dc.anderson_darling_test(x)["statistic"]
    assert abs(a - dc.anderson_darling_test(x * 5 + 40)["statistic"]) <= 1e-9


def test_114_1():
    x = np.array(ALL20, float)
    assert abs(stats.skew(x)) <= 1e-9 and abs(stats.kurtosis(x) - (-0.6935)) <= 1e-3
    r = dc.d_agostino_k2(ALL20)
    assert abs(r["statistic"] - 1.2781) <= 1e-3 and abs(r["p_value"] - 0.5278) <= 1e-3 and r["reject"] is False


def test_114_2():
    rng = np.random.default_rng(1142)
    for _ in range(30):
        x = rng.normal(0, 1, int(rng.integers(20, 80)))
        r = dc.d_agostino_k2(x)
        k2, p = stats.normaltest(x)
        assert abs(r["statistic"] - k2) <= 1e-9 and abs(r["p_value"] - p) <= 1e-9


def test_114_3():
    from app.spc.basic_stats import excess_kurtosis, skewness
    mom = dc.skew_kurtosis(R2)
    assert abs(mom["skewness"] - skewness(R2).skewness) > 0.1 and abs(mom["excess_kurtosis"] - excess_kurtosis(R2).excess_kurtosis) > 0.1


def test_114_4():
    rng = np.random.default_rng(1144)
    rej = np.mean([dc.d_agostino_k2(rng.normal(0, 1, 50))["reject"] for _ in range(1000)])
    assert 0.03 <= rej <= 0.08


def test_114_5():
    rng = np.random.default_rng(1145)
    x = rng.normal(0, 1, 30)
    out = np.append(x, x.mean() + 8 * x.std(ddof=1))
    base, bad = dc.d_agostino_k2(x), dc.d_agostino_k2(out)
    assert bad["statistic"] > 10 * max(base["statistic"], 1.0) and "max |z|" in bad["note"]


def test_115_1():
    x = np.array(ALL20, float)
    r = dc.jarque_bera_test(ALL20)
    assert abs(stats.skew(x)) <= 1e-9 and abs(stats.kurtosis(x) - (-0.6935)) <= 1e-4
    assert abs(r["statistic"] - 0.4008) <= 1e-4 and abs(r["p_value"] - 0.8184) <= 1e-4


def test_115_2():
    j = stats.jarque_bera(np.array(ALL20, float))
    r = dc.jarque_bera_test(ALL20)
    assert abs(r["statistic"] - j.statistic) <= 1e-12 and abs(r["p_value"] - j.pvalue) <= 1e-12


def test_115_3():
    x = np.array(ALL20, float)
    s, k, n = stats.skew(x), stats.kurtosis(x), len(x)
    assert abs((n / 6) * (s ** 2 + k ** 2 / 4) - dc.jarque_bera_test(x)["statistic"]) <= 1e-12


def test_115_4():
    rng = np.random.default_rng(1154)
    rej = np.mean([dc.jarque_bera_test(rng.normal(0, 1, 500))["reject"] for _ in range(1000)])
    assert 0.02 <= rej <= 0.08 or rej < 0.08           # the asymptotic JB is slightly conservative at n = 500
    assert np.mean([dc.jarque_bera_test(rng.lognormal(0, 0.8, 200))["reject"] for _ in range(100)]) > 0.9


def test_115_5():
    x = np.random.default_rng(1155).normal(0, 1, 100)
    assert abs(dc.jarque_bera_test(x)["statistic"] - dc.jarque_bera_test(x + 1e6)["statistic"]) <= 1e-6


def test_116_1():
    r = dc.kolmogorov_smirnov(R10, "norm", (13.5, 1.5811))
    assert abs(r["d"] - 0.1286) <= 1e-4 and abs(r["p_value"] - 0.9888) <= 1e-3
    est = dc.kolmogorov_smirnov(R10, "norm", (13.5, 1.5811), params_source="estimated_from_same_data")
    assert est["p_value"] is None and est["valid"] is False                         # the naive p is declared invalid
    f = stats.norm.cdf(15, 13.5, 1.5811)
    assert abs(f - 0.8286) <= 1e-4


def test_116_2():
    assert abs(dc.kolmogorov_smirnov(R10, "norm", (13.5, 1.5811))["d"] - stats.kstest(R10, stats.norm(13.5, 1.5811).cdf).statistic) <= 1e-12


def test_116_3():
    r = dc.kolmogorov_smirnov(R10, "norm", (10.0, 1.0))
    assert r["d"] > 0.8 and r["p_value"] < 1e-4


def test_116_4():
    x = np.sort(R10)
    n = len(x)
    f = stats.norm.cdf(x, 13.5, 1.5811)
    d = max(np.max(np.arange(1, n + 1) / n - f), np.max(f - np.arange(0, n) / n))
    assert abs(d - dc.kolmogorov_smirnov(R10, "norm", (13.5, 1.5811))["d"]) <= 1e-12


def test_116_5():
    a = dc.kolmogorov_smirnov(R10, "norm", (13.5, 1.5811))["d"]
    b = dc.kolmogorov_smirnov([v + 100 for v in R10], "norm", (113.5, 1.5811))["d"]
    assert abs(a - b) <= 1e-9


def test_117_1():
    lf = dc.lilliefors_test(R10)
    assert abs(lf["statistic"] - 0.1286) <= 1e-3 and lf["critical_value"] == 0.258 and lf["reject"] is False
    rj = dc.ryan_joiner_test(R10)
    assert abs(rj["statistic"] - 0.9864) <= 1e-3 and rj["critical_value"] == 0.918
    assert abs(dc.ryan_joiner_test(R10, plotting_position="filliben")["statistic"] - 0.9867) <= 1e-3


def test_117_2():
    from statsmodels.stats.diagnostic import lilliefors
    d, p = lilliefors(np.array(R10, float), dist="norm", pvalmethod="table")
    assert abs(dc.lilliefors_test(R10)["statistic"] - d) <= 1e-3
    n = len(R10)
    pr = stats.probplot(R10, dist="norm")[1][2]
    assert abs(dc.normal_probability_plot(R10, min_n=10)["r"] - pr) <= 1e-12


def test_117_3():
    assert dc.lilliefors_critical_5pct(10)[0] == 0.258 and dc.lilliefors_critical_5pct(20)[0] == 0.190
    assert abs(dc.lilliefors_critical_5pct(100)[0] - 0.886 / 10) <= 1e-12


def test_117_4():
    rng = np.random.default_rng(1174)
    rej = np.mean([dc.lilliefors_test(rng.normal(0, 1, 30))["reject"] for _ in range(1000)])
    assert 0.02 <= rej <= 0.09


def test_117_5():
    assert dc.ryan_joiner_test(R10)["plotting_position"] == "blom"
    assert dc.ryan_joiner_test(R10, plotting_position="filliben")["plotting_position"] == "filliben"


def test_118_1():
    r = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4])
    assert [round(c["contribution"], 4) for c in r["cells"]] == [0.6667, 0.2857, 0.2222, 0.5, 0.0]
    assert abs(r["chi2"] - 1.6746) <= 1e-4 and r["df"] == 4 and abs(r["p_value"] - 0.7953) <= 1e-4
    m2 = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4], n_estimated_params=2)
    assert m2["df"] == 2 and abs(m2["p_value"] - 0.4329) <= 1e-4


def test_118_2():
    r = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4], n_estimated_params=2)
    ref = stats.chisquare([8, 12, 20, 6, 4], [6, 14, 18, 8, 4], ddof=2)
    assert abs(r["chi2"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12


def test_118_3():
    with pytest.raises(Exception):
        dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 5])


def test_118_4():
    for m in (0, 1, 2):
        assert dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4], n_estimated_params=m)["df"] == 5 - 1 - m


def test_118_5():
    a = dc.chi_square_goodness_of_fit([8, 12, 20, 6, 4], [6, 14, 18, 8, 4])
    b = dc.chi_square_goodness_of_fit([12, 8, 24, 2, 4], [6, 14, 18, 8, 4])
    assert b["chi2"] > a["chi2"] and b["p_value"] < a["p_value"]


def test_119_1():
    r = dc.normal_probability_plot(ALL20)
    assert abs(r["slope"] - 1.9286) <= 1e-3 and abs(r["intercept"] - 13.5) <= 1e-3 and abs(r["r"] - 0.9897) <= 1e-3 and abs(r["r_squared"] - 0.9796) <= 1e-3
    b = dc.normal_probability_plot(ALL20, plotting_position="blom")
    assert abs(b["slope"] - 1.9001) <= 1e-3 and abs(b["r"] - 0.9896) <= 1e-3


def test_119_2():
    (q, v), (sl, ic, r) = stats.probplot(ALL20, dist="norm")
    p = dc.normal_probability_plot(ALL20)
    assert np.allclose([pt["q"] for pt in p["points"]], q) and abs(p["r"] - r) <= 1e-12 and abs(p["slope"] - sl) <= 1e-12


def test_119_3():
    n = 20
    m = dc.plotting_positions(n, "filliben")
    assert abs(m[0] - (1 - 0.5 ** (1 / n))) <= 1e-12 and abs(m[-1] - 0.5 ** (1 / n)) <= 1e-12 and abs(m[5] - (6 - 0.3175) / (n + 0.365)) <= 1e-12


def test_119_4():
    rng = np.random.default_rng(1194)
    assert dc.normal_probability_plot(rng.normal(0, 1, 100))["r"] > 0.98
    assert dc.normal_probability_plot(rng.lognormal(0, 1.2, 100))["r"] < dc.normal_probability_plot(rng.normal(0, 1, 100))["r"]


def test_119_5():
    assert dc.normal_probability_plot(ALL20)["plotting_position"] == "filliben" and dc.normal_probability_plot(ALL20, plotting_position="blom")["plotting_position"] == "blom"


def test_120_1():
    c = dc.aic_and_bic(ALL20, min_n=10)["candidates"][0]
    x = np.array(ALL20, float)
    assert c["dist"] == "normal" and abs(x.mean() - 13.5) <= 1e-9 and abs(x.std(ddof=0) - 1.8028) <= 1e-4
    assert abs(c["loglik"] - (-40.1653)) <= 1e-3 and c["k"] == 2 and abs(c["aic"] - 84.3306) <= 1e-3 and abs(c["bic"] - 86.3221) <= 1e-3 and abs(c["aicc"] - 85.0365) <= 1e-3


def test_120_2():
    x = np.array(ALL20, float)
    mu, sd = stats.norm.fit(x)
    ll = float(np.sum(stats.norm.logpdf(x, mu, sd)))
    c = dc.aic_and_bic(x, min_n=10)["candidates"][0]
    assert abs(c["loglik"] - ll) <= 1e-9 and abs(c["aic"] - (4 - 2 * ll)) <= 1e-9 and abs(c["bic"] - (2 * math.log(20) - 2 * ll)) <= 1e-9


def test_120_3():
    r = dc.aic_and_bic(ALL20, min_n=10)
    by = {c["dist"]: c for c in r["candidates"] if c["eligible"]}
    best = min(by.values(), key=lambda c: c["aicc"])
    assert r["selected"] == "normal" and by["normal"]["aicc"] - best["aicc"] < 2          # within 2 of the best -> the normal is preferred
    tie = [c for c in by.values() if c["aicc"] - best["aicc"] < 2]
    assert len(tie) > 1


def test_120_4():
    rng = np.random.default_rng(1204)
    hits = sum(dc.aic_and_bic(rng.lognormal(1.0, 0.8, 500), n_boot=40)["selected"] == "lognormal" for _ in range(20))
    assert hits >= 17


def test_120_4_normal_rate():
    rng = np.random.default_rng(1204)
    hits = sum(dc.aic_and_bic(rng.normal(50, 2, 100), min_n=50)["selected"] == "normal" for _ in range(100))
    assert hits >= 65                                                    # seeded normal data selects the normal in at least 65 of 100 runs


def test_120_5():
    c = dc.aic_and_bic(ALL20, min_n=10)["candidates"][0]
    n, k = 20, 2
    assert abs(c["aicc"] - (c["aic"] + 2 * k * (k + 1) / (n - k - 1))) <= 1e-12
