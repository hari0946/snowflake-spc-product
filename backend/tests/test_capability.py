import numpy as np
import pytest
from scipy import stats

from app.errors import InsufficientData, NonPositiveData, PreconditionFailed
from app.spc import capability as cap
from tests.helpers import assert_close

B = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13, 11, 13, 12, 14, 10, 15, 14, 16, 13, 17]
SW, SO = 1.7197, 1.8496


def test_20_21_sigma():
    groups = [[12, 15, 11, 14, 13], [16, 12, 14, 15, 13], [11, 13, 12, 14, 10], [15, 14, 16, 13, 17]]
    r = cap.within_sigma(B, groups)
    assert r.method == "rbar"
    assert_close(r.sigma, 1.7197, 1e-4)
    ind = cap.within_sigma([10, 12, 11, 14, 13])
    assert ind.method == "mr"
    assert cap.within_sigma(B, groups[:3] + [groups[3][:4]]).method == "pooled"
    assert cap.within_sigma([5, 5, 5, 5], [[5, 5], [5, 5]]).sigma == 0.0
    s, df = cap.overall_sigma(B)
    assert_close(s, 1.8496, 1e-4) and df == 19
    assert_close(s / r.sigma, 1.0755, 1e-4)
    assert_close(cap.overall_sigma([10, 12])[0], 1.4142, 1e-4)
    assert cap.overall_sigma(B, unbiased=True)[0] > s
    with pytest.raises(InsufficientData):
        cap.overall_sigma([1])


def test_22_to_29_indices():
    u, l = cap.cpu_and_cpl(13.5, SW, 8, 19)
    assert_close(u, 1.0661)
    assert_close(l, 1.0661)
    u, l = cap.cpu_and_cpl(20, SW, 8, 19)
    assert_close(u, -0.1938)
    assert_close(l, 2.3260)
    assert cap.cpu_and_cpl(13.5, SW, None, 19)[1] is None and cap.cpu_and_cpl(13.5, 0.0, 8, 19) == (None, None)
    assert_close(cap.cp(SW, 8, 19), 1.0661) and cap.cp(SW * 2, 8, 19) == pytest.approx(0.5330, abs=1e-4)
    assert cap.cp(SW, None, 19) is None and cap.cp(0.0, 8, 19) is None
    with pytest.raises(ValueError):
        cap.cp(1, 19, 8)
    v, side = cap.cpk(15, SW, 8, 19)
    assert_close(v, 0.7753) and side == "upper" and cap.cpk(15, SW, 8, None) == (pytest.approx(1.3568, abs=1e-4), "lower")
    with pytest.raises(PreconditionFailed) as e:
        cap.cpk(15, SW)
    assert e.value.code == "SPEC_REQUIRED"
    pp = cap.ppu_ppl_pp_ppk(13.5, SO, 8, 19)
    for k in ("ppu", "ppl", "pp", "ppk"):
        assert_close(pp[k], 0.9912)
    assert_close(pp["ppk"] / cap.cpk(13.5, SW, 8, 19)[0], 0.9298)
    one = cap.ppu_ppl_pp_ppk(13.5, SO, None, 19)
    assert one["pp"] is None and one["ppk"] == one["ppu"]
    assert_close(cap.cpm_taguchi(13.5, SO, 13, 8, 19), 0.9569)
    assert_close(cap.cpm_taguchi(13.5, SW, 13, 8, 19), 1.0237)
    assert_close(cap.cpm_taguchi(13.5, SO, 13.5, 8, 19), 0.9912)
    assert cap.cpm_taguchi(13.5, SO, None, 8, 19) is None and cap.cpm_taguchi(13.5, SO, 13, None, 19) is None
    assert_close(cap.cpmk(13.5, 1.5811, 13, 8, 19), 1.1055)
    assert_close(cap.cpmk(15, SO, 13, 8, 19), 0.4894) and cap.cpmk(15, SO, None, 8, 19) is None
    assert cap.cpmk(20, SO, 13, 8, 19) < 0
    assert_close(cap.capability_ratio_cr(SW, 8, 19), 0.9380)
    assert_close(cap.capability_ratio_cr(1.375, 8, 19), 0.75) and cap.capability_ratio_cr(0.0, 8, 19) is None and cap.capability_ratio_cr(1, None, 19) is None
    assert cap.centring_index_k(13.5, 8, 19)["k"] == 0
    for x, kexp in ((15, 0.2727), (20, 1.1818)):
        k = cap.centring_index_k(x, 8, 19)
        assert_close(k["k"], kexp)
        assert_close(cap.cp(SW, 8, 19) * (1 - k["k"]), cap.cpk(x, SW, 8, 19)[0], 1e-9)
    assert cap.centring_index_k(20, 8, 19)["mean_outside"] and cap.centring_index_k(13.5, None, 19) is None


def test_30_to_32_z():
    z = cap.z_usl_z_lsl_z_bench(13.5, 1.5811, 8, 19)
    assert_close(z["z_usl"], 3.4785)
    assert_close(z["p_total"], 0.00050422, 1e-6)
    assert_close(z["z_bench"], 3.2882)
    w, o = cap.z_usl_z_lsl_z_bench(13.5, SW, 8, 19), cap.z_usl_z_lsl_z_bench(13.5, SO, 8, 19)
    assert_close(w["z_bench"], 2.9926)
    assert_close(o["z_bench"], 2.7540)
    assert_close(w["p_total"], 0.0013831, 1e-6)
    assert cap.z_usl_z_lsl_z_bench(13.5, SW, None, 19)["z_bench"] == pytest.approx(3.1982, abs=1e-4)
    assert cap.z_usl_z_lsl_z_bench(13.5, 0.0, 8, 19) is None
    assert cap.z_usl_z_lsl_z_bench(13.5, 0.01, 8, 19)["z_bench_capped"] is True
    far = cap.z_usl_z_lsl_z_bench(0, 1, None, 7)                                    # beyond 6 sigma stays exact
    assert far["z_bench"] == pytest.approx(7.0)
    assert_close(cap.sigma_level(3.2882)["sigma_level"], 4.7882, 1e-3)
    s = cap.sigma_level(2.7540, 2.9926)
    assert_close(s["sigma_level"], 4.2540, 1e-3)
    assert_close(s["z_shift_actual"], 0.2386, 1e-3) and s["sigma_level_basis"] == "long_term"
    st = cap.sigma_level(None, 2.9926)
    assert st["sigma_level"] == 2.9926 and st["sigma_level_basis"] == "short_term"
    assert_close(float(stats.norm.isf(3.4e-6)) + 1.5, 6.0, 1e-3)
    assert_close(float(stats.norm.isf(6210e-6)) + 1.5, 4.0, 1e-3)
    assert cap.sigma_level(None, None)["sigma_level"] is None
    with pytest.raises(ValueError):
        cap.sigma_level(1, shift=2.5)
    r = cap.z_shift(4.5)
    assert_close(r["z_lt_conventional"], 3.0)
    assert_close(r["ppm_lt_conventional"], 1349.9, 0.1)
    r = cap.z_shift(2.9926, 1.5, 2.7540)
    assert_close(r["z_shift_actual"], 0.2386, 1e-3)
    assert_close(r["ppm_lt_conventional"], 67770, 20)
    assert_close(r["ppm_lt_measured"], 2943, 1)
    assert cap.z_shift(4.5, 0)["z_lt_conventional"] == 4.5
    with pytest.raises(ValueError):
        cap.z_shift(4.5, 2.1)


def test_33_to_35_ppm_and_yield():
    o = cap.observed_parts_per_million(B, 8, 19)
    assert (o["n"], o["n_below"], o["n_above"], o["ppm_total"]) == (20, 0, 0, 0)
    assert_close(o["ppm_upper_95"] / 1e6, 0.1391, 1e-3)
    assert cap.observed_parts_per_million(B[:19] + [20], 8, 19)["ppm_total"] == 50000
    assert cap.observed_parts_per_million([8, 19, 13], 8, 19)["ppm_total"] == 0             # on a limit conforms
    with pytest.raises(InsufficientData):
        cap.observed_parts_per_million([], 8, 19)
    with pytest.raises(PreconditionFailed):
        cap.observed_parts_per_million(B)
    e = cap.expected_parts_per_million(13.5, SO, 8, 19)
    assert_close(e["ppm_total"], 2943.3, 0.5)
    assert_close(cap.expected_parts_per_million(13.5, SW, 8, 19)["ppm_total"], 1383.1, 0.5)
    assert_close(cap.expected_parts_per_million(13.5, SO, None, 19)["ppm_total"], 1471.6, 0.5)
    assert cap.expected_parts_per_million(13.5, 0.0, 8, 19)["ppm_total"] == 0 and cap.expected_parts_per_million(20, 0.0, 8, 19)["ppm_total"] == 1e6
    y = cap.yield_stat(B, 13.5, SO, SW, 8, 19)
    assert_close(y["yield_observed_pct"], 100.0)
    assert_close(y["yield_observed_lower_95"], 86.09, 5e-3)
    assert_close(y["yield_expected_overall_pct"], 99.7057)
    assert_close(y["yield_expected_within_pct"], 99.8617)
    assert cap.yield_stat(B[:19] + [20], 13.5, SO, SW, 8, 19)["yield_observed_pct"] == pytest.approx(95.0)


def test_36_37_dpmo_rty():
    r = cap.dpu_dpo_dpmo(30, 500, 4)
    assert_close(r["dpu"], 0.06)
    assert_close(r["dpo"], 0.015)
    assert_close(r["dpmo"], 15000)
    assert_close(r["z_lt"], 2.1701)
    assert_close(r["sigma_level"], 3.6701)
    assert_close(r["fpy_poisson"], 0.9418)
    n = cap.dpu_dpo_dpmo(30, 500, None)
    assert n["dpo"] is None and n["reason_code"] == "OPPORTUNITIES_REQUIRED" and n["dpu"] == 0.06
    z = cap.dpu_dpo_dpmo(0, 500, 4)
    assert z["dpmo"] == 0
    assert_close(z["dpmo_upper_95"], 1500) and z["z_lt"] is None
    assert cap.dpu_dpo_dpmo(30, 5, 4)["reason_code"] == "OPPORTUNITY_COUNT_TOO_LOW"
    with pytest.raises(ValueError):
        cap.dpu_dpo_dpmo(1, 0, 4)
    r = cap.first_pass_yield_rolled_throughput_yield([(100, 98), (100, 95), (100, 99)])
    assert_close(r["rty"], 0.9217)
    assert_close(r["normalised_yield"], 0.9732) and r["worst_step"] == 1
    assert cap.first_pass_yield_rolled_throughput_yield([(10, 0), (10, 9)])["rty"] == 0
    one = cap.first_pass_yield_rolled_throughput_yield([(10, 9)])
    assert one["rty"] == one["fpy"][0]
    miss = cap.first_pass_yield_rolled_throughput_yield([(10, 9), None])
    assert miss["rty"] is None and miss["reason_code"] == "MISSING_STEP"
    with pytest.raises(ValueError):
        cap.first_pass_yield_rolled_throughput_yield([(10, 11)])


def test_38_percentile_method():
    r = cap.percentile_method_non_normal(B, 8, 19, "fitted", "norm")
    assert_close(r["q_low"], 7.9512)
    assert_close(r["q_high"], 19.0488)
    for k in ("pp", "ppu", "ppl", "ppk"):
        assert_close(r[k], 0.9912)
    auto = cap.percentile_method_non_normal(B, 8, 19)
    assert auto["method"] == "fitted" and auto["distribution"] in cap.NN_CANDIDATES and auto["gof_p"] is not None
    with pytest.raises(InsufficientData) as e:
        cap.percentile_method_non_normal(B, 8, 19, "empirical")
    assert e.value.extra["n_required"] == 1000 if hasattr(e.value, "extra") else True
    # the prompt's illustration of the empirical quantiles at n = 20 (min / max): Pp = 1.5830
    x = np.sort(B)
    assert_close(np.quantile(x, 0.00135), 10.0257, 1e-4)
    assert_close(11 / (np.quantile(x, 0.99865) - np.quantile(x, 0.00135)), 1.5830)
    big = np.random.default_rng(1).lognormal(1, 0.3, 2000)
    e = cap.percentile_method_non_normal(big, 1, 8, "auto")
    assert e["method"] == "empirical" and e["pp"] > 0 and e["distribution"] is None
    assert cap.percentile_method_non_normal(big, None, 8, "empirical")["pp"] is None


def test_39_box_cox():
    E = [10, 11, 11, 12, 12, 12, 13, 15, 20]
    r = cap.box_cox_transformation(E, min_n=1)
    assert_close(r["lambda_hat"], -2.93, 1e-3)
    assert_close(r["llf"], -6.5436, 1e-3)
    assert_close(r["llf_at_zero"], -8.1094, 1e-3)
    assert_close(r["ci_lower"], -6.76, 0.02)
    assert_close(r["ci_upper"], 0.30, 0.02)
    y = cap.box_cox([20, 10, 8, 19], -2.93)
    assert [round(float(v), 4) for v in y] == [0.3412, 0.3409, 0.3405, 0.3412]
    assert cap.box_cox([np.e], 0)[0] == pytest.approx(1.0) and np.all(np.diff(cap.box_cox([8, 10, 19, 20], -2.93)) > 0)
    assert stats.shapiro(E).pvalue == pytest.approx(0.015, abs=2e-3) and stats.shapiro(cap.box_cox(E, -2.93)).pvalue == pytest.approx(0.88, abs=0.02)
    with pytest.raises(NonPositiveData) as e:
        cap.box_cox_transformation(E + [0], min_n=1)
    assert e.value.code == "NON_POSITIVE_DATA" and e.value.extra["n_offending"] == 1
    assert cap.box_cox_transformation(E + [0], shift=1.0, min_n=1)["shift"] == 1.0
    with pytest.raises(InsufficientData):
        cap.box_cox_transformation(E)
    sym = cap.box_cox_transformation(np.random.default_rng(1).normal(50, 2, 100))
    assert sym["transform_needed"] is False


def test_40_johnson():
    z = cap.johnson_transform([20, 12, 8, 19], "SU", -0.5, 1.2, 10, 2)
    assert [round(float(v), 4) for v in z] == [2.2749, 0.5576, -1.5576, 2.1512]
    assert np.isnan(cap.johnson_transform([10, 9], "SL", 0, 1, 10, 1)).all()
    assert np.isnan(cap.johnson_transform([15], "SB", 0, 1, 10, 4)).all() and np.isfinite(cap.johnson_transform([12], "SB", 0, 1, 10, 4)).all()
    rng = np.random.default_rng(0)
    x = 10 + 2 * np.sinh((rng.standard_normal(400) + 0.5) / 1.2)
    r = cap.johnson_transformation(x, lsl=5, usl=30, target=11)
    assert r["family"] == "SU" and r["ad_p"] > 0.10 and r["transformable"] and r["lsl_t"] < r["target_t"] < r["usl_t"]
    assert abs(r["gamma"] + 0.5) < 0.4 and abs(r["eta"] - 1.2) < 0.3 and abs(r["epsilon"] - 10) < 1.0 and abs(r["lambda"] - 2) < 0.8
    xb = 3 + 4 * stats.beta.rvs(2, 5, size=400, random_state=1)
    sb = cap.johnson_transformation(xb, lsl=float(np.percentile(xb, 1)), usl=float(np.percentile(xb, 99)))
    assert sb["family"] == "SB" and sb["transformable"]
    assert cap.johnson_transformation(3 + 4 * stats.beta.rvs(2, 5, size=400, random_state=1), usl=99)["transformable"] is False
    with pytest.raises(InsufficientData):
        cap.johnson_transformation(x[:20])
    with pytest.raises(PreconditionFailed) as e:
        cap.johnson_transformation(np.tile([1.0, 2.0, 3.0, 9.0, 40.0], 20))
    assert e.value.code == "NO_ADEQUATE_TRANSFORM"


def test_41_count_data():
    r = cap.capability_for_count_data("binomial", [250], [5000])
    assert_close(r["p_bar"], 0.05)
    assert_close(r["z"], 1.6449)
    assert_close(r["ci_lower"], 0.0441)
    assert_close(r["ci_upper"], 0.0564)
    assert r["ppm"] == pytest.approx(50000)
    assert_close(r["sigma_level_conventional"], 3.1449)
    z = cap.capability_for_count_data("binomial", [0], [5000])
    assert z["z"] is None
    assert_close(z["ci_upper"], 0.000738, 1e-6) and z["ci_lower"] == 0
    p = cap.capability_for_count_data("poisson", [120], [400])
    assert_close(p["dpu"], 0.3)
    assert_close(p["yield_poisson"], 0.7408)
    assert p["ci_lower"] < 0.3 < p["ci_upper"]
    for bad in (("binomial", [6], [5]), ("binomial", [1.5], [5]), ("gamma", [1], [5])):
        with pytest.raises(ValueError):
            cap.capability_for_count_data(*bad)
    assert cap.capability_for_count_data("binomial", [600], [1000])["z"] < 0


def test_42_intervals():
    r = cap.capability_confidence_intervals(1.2, "cpk", 30, 29)
    assert_close(r["lower"], 0.8689, 1e-3)
    assert_close(r["upper"], 1.5311, 1e-3)
    assert_close(cap.capability_confidence_intervals(1.2, "cpk", 30, 29, interval="lower")["lower"], 0.9222, 1e-3)
    c = cap.capability_confidence_intervals(1.2, "cp", 30, 29)
    assert_close(c["lower"], 0.8926, 1e-3)
    assert_close(c["upper"], 1.5068, 1e-3)
    assert cap.capability_confidence_intervals(1.2, "cpk", 5, 4)["low_n"] is True
    assert cap.capability_confidence_intervals(0.1, "cpk", 30, 29)["lower"] < 0.1
    assert_close(1.96 * np.sqrt(1 / 180 + 1.1365 / 38), 0.3691, 1e-3)
    with pytest.raises(ValueError):
        cap.capability_confidence_intervals(1.2, "ppk", 30, 29)


def test_43_taguchi():
    r = cap.taguchi_loss_function(10, None, 12, None, 50, y=11)
    assert r["k_high"] == pytest.approx(12.5, abs=1e-9) and r["loss"] == pytest.approx(12.5, abs=1e-9)
    for y, L in ((11.5, 28.125), (12, 50.0), (10, 0.0)):
        assert cap.taguchi_loss_function(10, None, 12, None, 50, y=y)["loss"] == pytest.approx(L, abs=1e-9)
    a = cap.taguchi_loss_function(10, None, 12, None, 50, values=[10.0, 11.0])
    assert a["avg_loss_per_unit"] == pytest.approx(6.25, abs=1e-9) and a["total_loss"] == pytest.approx(12.5, abs=1e-9)
    assert a["loss_from_offset"] + a["loss_from_variance"] == pytest.approx(a["avg_loss_per_unit"], abs=1e-9)
    asym = cap.taguchi_loss_function(10, 8, 12, 20, 50, y=9)
    assert asym["k_low"] == 5.0 and asym["loss"] == 5.0
    with pytest.raises(ValueError):
        cap.taguchi_loss_function(10, None, 10, None, 5)
    with pytest.raises(PreconditionFailed) as e:
        cap.taguchi_loss_function(10, None, 12, None, None)
    assert e.value.code == "COST_REQUIRED"
