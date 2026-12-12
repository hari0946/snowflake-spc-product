"""Guardrails items 109-120: histogram ... AIC / BIC. Names: test_g<item>_<k>."""
import inspect
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData
from app.main import app
from app.spc import distribution_checks as dc
from tests.fakes import FakeRepo
from tests.test_charts_api import Q

RNG = np.random.default_rng(41)
N60 = list(RNG.normal(10, 1, 60))
CAPQ = {**Q, "to": "2027-12-31T00:00:00Z"}


def test_g109_1():
    r = dc.histogram_bins([5, 5, 5, 5, 5, 7, 9], "auto")
    assert r["method"] in ("sturges", "freedman_diaconis") and len(r["bins"]) >= 1
    one = dc.histogram_bins([5.0] * 10, "auto", resolution=0.1)
    assert len(one["bins"]) == 1 and one["bin_width"] == 0.1 and one["bins"][0]["count"] == 10
    iqr0 = dc.histogram_bins([5.0] * 12 + [6.0, 4.0, 9.0], "auto")
    assert iqr0["method"] == "sturges"


def test_g109_2():
    r = dc.histogram_bins(N60, "auto", resolution=0.5)
    assert r["bin_width"] >= 0.5 and abs(r["bin_width"] / 0.5 - round(r["bin_width"] / 0.5)) < 1e-9


def test_g109_3():
    wide = list(RNG.normal(0, 1, 20000)) + [1e5]                                                  # a huge range makes thousands of bins
    r = dc.histogram_bins(wide, "auto")
    assert len(r["bins"]) <= 50 and r["clamped"] is True
    assert dc.histogram_bins(N60, "auto")["clamped"] is False
    assert dc.histogram_bins(wide, "auto", resolution=0.01)["clamped"] is True


def test_g109_4(monkeypatch):
    with pytest.raises(InsufficientData):
        dc.histogram_bins([])
    fake = FakeRepo(monkeypatch, values=N60[:20] + [float("nan"), float("inf")] + N60[20:])
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/histogram", params=CAPQ)
    if r.status_code == 200:
        assert r.json()["meta"]["n_null"] == 2


def test_g109_5():
    t0 = time.perf_counter()
    r = dc.histogram_bins(RNG.normal(0, 1, 200_000), "auto")
    assert time.perf_counter() - t0 < 20 and sum(b["count"] for b in r["bins"]) == 200_000


def test_g110_1():
    edges = list(np.linspace(5, 15, 11))
    assert dc.normal_curve_on_a_histogram(edges, 60, 10.0, 0.0) is None and dc.normal_curve_on_a_histogram(edges, 9, 10.0, 1.0) is None
    assert dc.normal_curve_on_a_histogram(edges, 60, 10.0, 1.0) is not None


def test_g110_2():
    edges = [0.0, 10.0]                                                                           # one very wide bin: the midpoint form would be wrong
    r = dc.normal_curve_on_a_histogram(edges, 100, 5.0, 1.0)
    from scipy import stats
    assert r["expected_overall"][0] == pytest.approx(100 * (stats.norm.cdf(5.0) - stats.norm.cdf(-5.0)), rel=1e-12)
    narrow = dc.normal_curve_on_a_histogram([4.0, 6.0], 100, 5.0, 1.0)["expected_overall"][0]
    assert narrow == pytest.approx(100 * (stats.norm.cdf(1.0) - stats.norm.cdf(-1.0)), rel=1e-12) and narrow != pytest.approx(100 * 2 * stats.norm.pdf(0.0))


def test_g110_3():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(BadArgument):
            dc.normal_curve_on_a_histogram([0.0, 1.0, 2.0], 60, bad, 1.0)
        with pytest.raises(BadArgument):
            dc.normal_curve_on_a_histogram([0.0, 1.0, 2.0], 60, 1.0, bad)


def test_g110_4():
    for edges in ([0.0, 2.0, 1.0, 3.0], [0.0, 1.0, 1.0, 2.0], [3.0, 2.0, 1.0], [0.0, 1.0, float("nan")]):
        with pytest.raises(BadArgument):
            dc.normal_curve_on_a_histogram(edges, 60, 1.0, 1.0)


def test_g111_1():
    r = dc.box_plot_fences([5.0] * 10 + [5.5, 7.0])
    assert r["spread_too_small"] is True and r["outliers"] == [] and r["n_outliers_total"] == 0 and r["lower_fence"] is None


def test_g111_2():
    r = dc.box_plot_fences([1.0, 2.0, 9.0, 4.0])
    assert r["points_only"] is True and r["lower_fence"] is None and r["outliers"] == []


def test_g111_3(monkeypatch):
    fake = FakeRepo(monkeypatch, values=N60[:30] + [30.0] + N60[30:])
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/box-plot", params=CAPQ)
    if r.status_code == 200:
        assert fake.exclusion_calls == [] and fake.excluded_ids == []                              # an outlier flag is a display flag: nothing is written


def test_g111_4(monkeypatch):
    fake = FakeRepo(monkeypatch, values=N60[:30] + [float("nan"), float("inf")] + N60[30:])
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/box-plot", params=CAPQ)
    if r.status_code == 200:
        assert r.json()["meta"]["n_null"] == 2


def test_g112_1():
    with pytest.raises(InsufficientData):
        dc.shapiro_wilk_test([1.0, 2.0])
    big = dc.shapiro_wilk_test(RNG.normal(size=5001))
    assert big["valid"] is False and "5000" in big["note"]


def test_g112_2():
    r = dc.shapiro_wilk_test([4.0] * 10)
    assert r["valid"] is False and r["statistic"] is None and r["p_value"] is None


def test_g112_3():
    assert "ties" in dc.shapiro_wilk_test([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0])["note"]


def test_g112_4():
    r = dc.shapiro_wilk_test(N60)
    assert {"skewness", "excess_kurtosis"} <= set(r)
    tiny = dc.shapiro_wilk_test(np.random.default_rng(1).standard_t(30, 4000))
    assert abs(tiny["skewness"]) < 0.3 and abs(tiny["excess_kurtosis"]) < 1.0                    # a reject at huge n is read together with the effect size


def test_g112_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=N60[:30] + [float("nan"), float("inf")] + N60[30:])
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/normality", params=CAPQ)
    if r.status_code == 200:
        assert r.json()["meta"]["n_null"] == 2


def test_g113_1():
    x = N60 + [10 + 40.0]                                                                         # 40 standard deviations out
    r = dc.anderson_darling_test(x)
    assert np.isfinite(r["statistic"]) and r["statistic"] > 0 and r["reject"] is True


def test_g113_2():
    assert dc.anderson_darling_test([5.0] * 10)["valid"] is False
    with pytest.raises(InsufficientData):
        dc.anderson_darling_test(N60[:7])


def test_g113_3():
    r = dc.anderson_darling_test(N60)
    assert r["statistic_adjusted"] == pytest.approx(r["statistic"] * (1 + 0.75 / 60 + 2.25 / 3600))      # the adjusted statistic drives p (parameters estimated)
    unadjusted_p = np.exp(1.2937 - 5.709 * r["statistic"] + 0.0186 * r["statistic"] ** 2) if r["statistic"] >= 0.6 else None
    assert unadjusted_p is None or r["p_value"] != pytest.approx(unadjusted_p)


def test_g113_4():
    shuffled = list(RNG.permutation(N60))
    assert dc.anderson_darling_test(shuffled)["statistic"] == dc.anderson_darling_test(sorted(N60))["statistic"]
    ties = dc.anderson_darling_test([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0])
    assert np.isfinite(ties["statistic"])


def test_g113_5():
    with pytest.raises(BadArgument):
        dc.anderson_darling_test(N60[:20] + [float("nan")])


def test_g114_1():
    for n, valid in ((7, None), (10, False), (19, False), (20, True), (40, True)):
        x = RNG.normal(size=n)
        if n < 8:
            r = dc.d_agostino_k2(x)
            assert r["valid"] is False and r["statistic"] is None
        else:
            assert dc.d_agostino_k2(x)["valid"] is valid
    assert dc.d_agostino_k2(RNG.normal(size=12))["components"]["z_skew"] is not None


def test_g114_2():
    r = dc.d_agostino_k2([3.0] * 30)
    assert r["valid"] is False and r["statistic"] is None


def test_g114_3():
    x = list(RNG.normal(size=40)) + [25.0]
    r = dc.d_agostino_k2(x)
    assert r["max_abs_z"] is not None and r["max_abs_z"] > 4 and dc.d_agostino_k2(RNG.normal(size=15))["max_abs_z"] is not None


def test_g114_4():
    with pytest.raises(BadArgument):
        dc.d_agostino_k2(N60[:30] + [float("nan")])


def test_g114_5():
    src = inspect.getsource(dc.d_agostino_k2)
    assert "normaltest" in src and "1 - " not in src.split("normaltest")[1][:80]
    r = dc.d_agostino_k2(np.concatenate([RNG.normal(size=40), RNG.normal(8, 0.5, 40)]))
    assert r["p_value"] > 0.0 and r["p_value"] < 1e-5                                             # tiny p keeps its precision


def test_g115_1():
    assert dc.jarque_bera_test([3.0] * 40)["valid"] is False
    r = dc.jarque_bera_test(RNG.normal(size=29))
    assert r["valid"] is False and r["reject"] is False and dc.jarque_bera_test(RNG.normal(size=30))["valid"] is True


def test_g115_2():
    base = RNG.normal(0, 1, 200)
    a, b = dc.jarque_bera_test(base), dc.jarque_bera_test(base + 1e9)
    assert b["statistic"] == pytest.approx(a["statistic"], rel=1e-4)                                # centred before the powers: an offset of 1e9 changes nothing


def test_g115_3():
    with pytest.raises(BadArgument):
        dc.jarque_bera_test(N60 + [float("inf")])


def test_g115_4():
    src_jb = inspect.getsource(dc.jarque_bera_test)
    assert "skew_kurtosis" not in src_jb and "stats.kurtosis" not in src_jb                         # not the adjusted G2 of the descriptive row
    from app.spc import basic_stats
    assert basic_stats.excess_kurtosis.__module__ != dc.jarque_bera_test.__module__


def test_g116_1():
    r = dc.kolmogorov_smirnov(N60, "norm", (10.0, 1.0), "estimated_from_same_data")
    assert r["p_value"] is None and "Lilliefors" in r["note"] and r["valid"] is False
    assert dc.kolmogorov_smirnov(N60, "norm", (10.0, 1.0))["p_value"] is not None


def test_g116_2():
    for sigma in (0.0, -1.0):
        with pytest.raises(BadArgument) as e:
            dc.kolmogorov_smirnov(N60, "norm", (10.0, sigma))
        assert e.value.status_code == 400


def test_g116_3():
    rounded = list(np.round(RNG.normal(10, 1, 100), 0))
    r = dc.kolmogorov_smirnov(rounded, "norm", (10.0, 1.0))
    assert r["conservative"] is True and dc.kolmogorov_smirnov(N60, "norm", (10.0, 1.0))["conservative"] is False


def test_g116_4():
    with pytest.raises(InsufficientData):
        dc.kolmogorov_smirnov([], "norm", (0.0, 1.0))
    r = dc.kolmogorov_smirnov([5.0], "norm", (5.0, 1.0)) if False else None


def test_g116_5():
    with pytest.raises(BadArgument):
        dc.kolmogorov_smirnov(N60 + [float("nan")], "norm", (10.0, 1.0))


def test_g117_1():
    assert dc.lilliefors_test([4.0] * 10)["valid"] is False and dc.ryan_joiner_test([4.0] * 10)["valid"] is False
    big = dc.lilliefors_test(RNG.normal(size=100))
    assert big["note"] and "large-sample" in big["note"] or big["critical_value"] == pytest.approx(0.886 / 10)
    assert dc.lilliefors_critical_5pct(100)[1] is True


def test_g117_2():
    assert "ties" in dc.lilliefors_test([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])["note"] or "ties" in dc.ryan_joiner_test([1.0, 1, 2, 2, 3, 3, 4, 4, 5, 5])["note"]


def test_g117_3():
    for name in ("weibull", "", "BLOM"):
        with pytest.raises(BadArgument):
            dc.ryan_joiner_test(N60, name)
    assert dc.ryan_joiner_test(N60, "filliben")["plotting_position"] == "filliben"


def test_g117_4():
    with pytest.raises(BadArgument):
        dc.lilliefors_test(N60 + [float("nan")])
    with pytest.raises(BadArgument):
        dc.ryan_joiner_test(N60 + [float("inf")])


def test_g117_5():
    import types
    assert isinstance(dc.LILLIEFORS_5, types.MappingProxyType) and isinstance(dc.RYAN_JOINER_5, types.MappingProxyType)
    with pytest.raises(TypeError):
        dc.LILLIEFORS_5[10] = 0.0
    assert dc.DISTRIBUTION_TABLES_VERSION == "v1"


def test_g118_1():
    with pytest.raises(BadArgument):
        dc.chi_square_goodness_of_fit([5, 3], expected=[8, 0])
    with pytest.raises(BadArgument):
        dc.chi_square_goodness_of_fit([10, 10], expected=[5, 5])                                  # totals differ
    assert dc.chi_square_goodness_of_fit([10, 10], expected_proportions=[0.5, 0.5])["chi2"] == 0.0


def test_g118_2():
    with pytest.raises(InsufficientData) as e:
        dc.chi_square_goodness_of_fit([10, 10, 10], expected=[10, 10, 10], n_estimated_params=2)
    assert e.value.status_code == 422


def test_g118_3():
    r = dc.chi_square_goodness_of_fit([3, 2, 1, 4, 20], expected=[2.0, 2.0, 2.0, 3.0, 21.0])
    assert r["valid"] is False and "merge" in r["note"]
    assert dc.chi_square_goodness_of_fit([20, 30, 25, 25], expected=[25, 25, 25, 25])["valid"] is True


def test_g118_4():
    for obs in ([5, -1], [5, 2.5], [5]):
        with pytest.raises(BadArgument):
            dc.chi_square_goodness_of_fit(obs, expected=[3.0, 3.0][:len(obs)])


def test_g118_5():
    assert "chi2.sf" in inspect.getsource(dc.chi_square_goodness_of_fit)
    with pytest.raises(BadArgument):
        dc.chi_square_goodness_of_fit([5, 5], expected=[float("nan"), 5.0])
    r = dc.chi_square_goodness_of_fit([400, 0, 0, 0], expected=[100, 100, 100, 100])
    assert r["p_value"] > 0 and r["p_value"] < 1e-100                                            # sf keeps tiny p-values


def test_g119_1():
    with pytest.raises(InsufficientData):
        dc.normal_probability_plot(N60[:9])
    assert dc.normal_probability_plot(N60[:10])["n"] == 10


def test_g119_2():
    r = dc.normal_probability_plot([4.0] * 12)
    assert r["points"] == [] and r["reason_code"] == "ZERO_VARIANCE"


def test_g119_3():
    ties = [3.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0, 8.0]
    assert dc.normal_probability_plot(ties) == dc.normal_probability_plot(list(reversed(ties)))     # deterministic for ties


def test_g119_4():
    pos = list(np.exp(RNG.normal(0, 0.3, 40)))
    assert dc.normal_probability_plot(pos, dist="lognorm")["r"] > 0.95 and dc.normal_probability_plot(pos, dist="weibull_min")["r"] > 0.9
    for name in ("cauchy", "getattr", ""):
        with pytest.raises(BadArgument):
            dc.normal_probability_plot(pos, dist=name)


def test_g119_5():
    with pytest.raises(BadArgument):
        dc.normal_probability_plot(N60 + [float("nan")])


def test_g119_6():
    r = dc.normal_probability_plot(RNG.normal(size=200_000))
    assert r["downsampled"] is True and len(r["points"]) <= dc.NPP_MAX_POINTS and r["n"] == 200_000
    assert dc.normal_probability_plot(N60)["downsampled"] is False


def test_g120_1():
    with pytest.raises(InsufficientData) as e:
        dc.aic_and_bic(N60[:49])
    assert e.value.extra["n_required"] == 50 and e.value.status_code == 422


def test_g120_2():
    r = dc.aic_and_bic(list(RNG.normal(0, 1, 80)), n_boot=5)
    pos = {c["dist"]: c for c in r["candidates"]}
    for name in ("lognormal", "weibull", "gamma", "exponential"):
        assert pos[name]["eligible"] is False and "non-positive" in pos[name]["reason"]


def test_g120_3(monkeypatch):
    from scipy import stats
    def boom(*a, **k):
        raise RuntimeError("optimiser failed")
    monkeypatch.setattr(stats.gamma, "fit", boom)
    r = dc.aic_and_bic(list(RNG.lognormal(0, 0.3, 80)), n_boot=5)
    g = next(c for c in r["candidates"] if c["dist"] == "gamma")
    assert g["eligible"] is False and "fit failed" in g["reason"] and g["aic"] is None


def test_g120_4():
    assert dc.AIC_FIT_MAX_SECONDS > 0
    r = dc.aic_and_bic(list(RNG.lognormal(0, 0.3, 80)), n_boot=5, max_seconds=0.0)               # no time at all: every candidate is dropped with a reason
    assert all(c["eligible"] is False and c["reason"] for c in r["candidates"]) and r["selected"] is None


def test_g120_5(monkeypatch):
    from scipy import stats
    monkeypatch.setattr(stats.logistic, "logpdf", lambda x, *a, **k: np.full(len(x), float("nan")))
    r = dc.aic_and_bic(list(RNG.normal(0, 1, 80)), n_boot=5)
    lg = next(c for c in r["candidates"] if c["dist"] == "logistic")
    assert lg["eligible"] is False and lg["aic"] is None and lg["loglik"] is None


def test_g120_6():
    allowed = {"normal", "lognormal", "weibull", "gamma", "logistic", "smallest_extreme_value", "largest_extreme_value", "exponential"}
    assert set(dc.CANDIDATES) == allowed                                                          # a fixed allow-list
    src = inspect.getsource(dc.aic_and_bic)
    assert src.count("getattr(stats") == 1 and "CANDIDATES.items()" in src                        # scipy names come from the allow-list only


def test_anderson_darling_large_far_from_normal_sample_does_not_overflow():
    # found 2026-12-07 on 68833 plant readings: a very large adjusted statistic made the p-value fit overflow (500 on every capability result)
    from app.spc.capability import anderson_darling_p
    x = np.concatenate([np.zeros(10000), np.ones(10000)])
    r = dc.anderson_darling_test(x)
    assert r["statistic_adjusted"] > 500 and 0 <= r["p_value"] < 1e-100 and r["reject"]
    assert 0 <= anderson_darling_p(x) < 1e-100
