"""Quality gates for items [95]-[102]: Z values, sigma level, Z shift, PPM, yield, DPMO, RTY."""
import math

import numpy as np
from scipy import stats

from app.spc.capability import (dpu_dpo_dpmo, expected_parts_per_million as eppm, first_pass_yield_rolled_throughput_yield as rty,
                                observed_parts_per_million as oppm, sigma_level, yield_stat, z_shift, z_usl_z_lsl_z_bench as zb)
from tests.quality_gates._cap import ALL20, LSL, USL


def test_95_1():
    s = math.sqrt(2.5)                                  # the gate figures use the unrounded s
    a = zb(13.5, s, LSL, USL)
    assert abs(a["z_usl"] - 3.4785) <= 1e-4 and abs(a["z_lsl"] - 3.4785) <= 1e-4 and abs(a["p_total"] - 0.00050422) <= 1e-7 and abs(a["z_bench"] - 3.2882) <= 1e-4
    w = zb(13.5, 1.7197, LSL, USL)
    assert abs(w["z_usl"] - 3.1982) <= 1e-4 and abs(w["p_total"] - 0.0013831) <= 1e-6 and abs(w["z_bench"] - 2.9926) <= 1e-4
    assert abs(zb(13.5, 1.8496, LSL, USL)["z_bench"] - 2.7540) <= 1e-4


def test_95_2():
    a = zb(13.5, 1.5811, LSL, USL)
    assert abs(a["p_total"] - 2 * stats.norm.sf(5.5 / 1.5811)) <= 1e-12 and abs(a["z_bench"] - stats.norm.isf(a["p_total"])) <= 1e-12


def test_95_3():
    a = zb(13.5, 1.7197, LSL, USL)
    assert abs(stats.norm.cdf(a["z_bench"]) - (1 - a["p_total"])) <= 1e-12


def test_95_4():
    a = zb(13.5, 1.7197, None, USL)
    assert abs(a["z_bench"] - a["z_usl"]) <= 1e-9 and a["z_lsl"] is None


def test_95_5():
    # the Z functions are pure; the label is attached where the sigma is chosen: within vs overall sigma give different values
    assert zb(13.5, 1.7197, LSL, USL)["z_bench"] != zb(13.5, 1.8496, LSL, USL)["z_bench"]


def test_96_1():
    assert abs(sigma_level(z_bench_lt=3.2882)["sigma_level"] - 4.7882) <= 1e-4
    assert abs(sigma_level(z_bench_lt=2.7540)["sigma_level"] - 4.2540) <= 1e-4
    assert abs(sigma_level(z_bench_st=2.9926)["sigma_level"] - 4.4926) > 1e-3        # +1.5 on a within value is never produced


def test_96_2():
    a = sigma_level(z_bench_lt=2.7540)
    b = sigma_level(z_bench_st=2.9926)
    assert a["sigma_level_basis"] == "long_term" and a["sigma_level"] == 2.7540 + 1.5
    assert b["sigma_level_basis"] == "short_term" and b["sigma_level"] == 2.9926


def test_96_3():
    r = sigma_level(z_bench_lt=2.7540, shift=0.0)
    assert r["sigma_level"] == 2.7540 and r["shift_convention"] == 0.0


def test_96_4():
    d = dpu_dpo_dpmo(66807, 1_000_000, 1)
    assert abs(d["z_lt"] - 1.5) <= 1e-3 and abs(stats.norm.isf(66807 / 1e6) - d["z_lt"]) <= 1e-12


def test_96_5():
    assert sigma_level(z_bench_lt=-0.5)["sigma_level"] == -0.5 + 1.5


def test_97_1():
    z = z_shift(4.5)
    assert abs(z["z_lt_conventional"] - 3.0) <= 1e-4 and abs(z["ppm_lt_conventional"] - 1349.9) <= 0.1
    m = z_shift(2.9926, 1.5, 2.7540)
    assert abs(m["z_shift_actual"] - 0.2386) <= 1e-4 and abs(m["z_lt_conventional"] - 1.4926) <= 1e-4
    assert abs(m["ppm_lt_conventional"] - 67770) <= 20 and m["z_lt_measured"] == 2.7540


def test_97_2():
    assert z_shift(4.5)["z_lt_measured"] is None
    assert z_shift(4.5, 1.5, 3.9)["z_lt_measured"] == 3.9


def test_97_3():
    for args in ((4.5,), (4.5, 1.5, 3.9)):
        r = z_shift(*args)
        assert abs(r["z_lt_conventional"] - (4.5 - 1.5)) <= 1e-12
        if len(args) > 1:
            assert abs(r["z_lt_measured"] - (4.5 - r["z_shift_actual"])) <= 1e-12


def test_97_4():
    z = z_shift(4.5)
    assert abs(z["ppm_lt_conventional"] - 1e6 * stats.norm.sf(3.0)) <= 1e-9


def test_97_5():
    assert len(ALL20) < 100                            # the 20-reading example is below the representativeness threshold of 100 readings


def test_98_1():
    o = oppm(ALL20, LSL, USL)
    assert o["n_below"] == 0 and o["n_above"] == 0 and o["ppm_total"] == 0
    assert abs(o["ppm_upper_95"] - 139_100) <= 20 and abs(1 - 0.05 ** (1 / 20) - 0.1391) <= 1e-4
    x = list(ALL20[:-1]) + [19.5]
    assert abs(oppm(x, LSL, USL)["ppm_total"] - 50_000) <= 1e-9
    assert oppm(list(ALL20[:-1]) + [19.0], LSL, USL)["n_above"] == 0


def test_98_2():
    assert abs(oppm(ALL20, LSL, USL)["ppm_upper_95"] / 1e6 - stats.beta.ppf(0.95, 1, 20)) <= 1e-12
    x = list(ALL20[:-2]) + [19.5, 7.5]
    k, n = 2, 20
    assert abs(oppm(x, LSL, USL)["ppm_upper_95"] / 1e6 - stats.beta.ppf(0.95, k + 1, n - k)) <= 1e-12


def test_98_3():
    o = oppm([8.0, 19.0, 13.0], LSL, USL)
    assert o["n_below"] == 0 and o["n_above"] == 0


def test_98_4():
    o = oppm([7.0, 20.0, 13.0, 13.0], LSL, USL)
    assert abs(o["ppm_total"] - (o["ppm_below"] + o["ppm_above"])) <= 1e-9


def test_98_5():
    o = oppm(ALL20, LSL, USL, n_excluded_out_of_spec=3)
    assert o["n_excluded_out_of_spec"] == 3 and o["ppm_total"] == 0


def test_99_1():
    so, sw = math.sqrt(65 / 19), 4.0 / 2.3259289                  # unrounded overall and within sigma
    o = eppm(13.5, so, LSL, USL)
    assert abs(5.5 / so - 2.9736) <= 1e-4 and abs(o["ppm_above"] / 1e6 - 0.0014716) <= 1e-7 and abs(o["ppm_total"] - 2943.3) <= 0.1
    w = eppm(13.5, sw, LSL, USL)
    assert abs(w["ppm_above"] / 1e6 - 0.00069156) <= 1e-8 and abs(w["ppm_total"] - 1383.1) <= 0.1
    assert abs(eppm(13.5, so, None, USL)["ppm_total"] - 1471.6) <= 0.1


def test_99_2():
    o = eppm(13.5, 1.8496, LSL, USL)
    assert abs(o["ppm_above"] - 1e6 * stats.norm.sf(5.5 / 1.8496)) <= 1e-9 and abs(o["ppm_below"] - 1e6 * stats.norm.cdf(-5.5 / 1.8496)) <= 1e-9


def test_99_3():
    assert abs(1e6 * stats.norm.sf(6.0) - 0.000987) <= 1e-6
    assert eppm(0.0, 1.0, None, 6.0)["ppm_above"] == 1e6 * stats.norm.sf(6.0)


def test_99_4():
    o = eppm(13.5, 1.8496, LSL, USL)
    assert abs(o["ppm_above"] - o["ppm_below"]) <= 1e-9


def test_99_5():
    assert eppm(13.5, 1.8496, LSL, USL)["ppm_total"] != eppm(13.5, 1.7197, LSL, USL)["ppm_total"]


def test_100_1():
    y = yield_stat(ALL20, 13.5, 1.8496, 1.7197, LSL, USL)
    assert y["yield_observed_pct"] == 100.0 and abs(y["yield_observed_lower_95"] - 100 * 0.05 ** (1 / 20)) <= 1e-9 and abs(y["yield_observed_lower_95"] - 86.09) <= 1e-2
    assert abs(y["yield_expected_overall_pct"] - 99.7057) <= 1e-4 and abs(y["yield_expected_within_pct"] - 99.8617) <= 1e-4
    x = list(ALL20[:-1]) + [19.5]
    assert yield_stat(x, 13.5, 1.8496, 1.7197, LSL, USL)["yield_observed_pct"] == 95.0


def test_100_2():
    y = yield_stat(ALL20, 13.5, 1.8496, 1.7197, LSL, USL)
    assert abs(y["yield_expected_overall_pct"] - (100 - eppm(13.5, 1.8496, LSL, USL)["ppm_total"] / 1e4)) <= 1e-9


def test_100_3():
    assert yield_stat([8.0, 19.0, 13.0], 13.5, 1.8, 1.7, LSL, USL)["yield_observed_pct"] == 100.0


def test_100_4():
    y = yield_stat(ALL20, 13.5, 1.0, 1.0, LSL, 19.0 + 6.0)
    assert y["yield_expected_overall_pct"] < 100.0 and f"{y['yield_expected_overall_pct']:.7f}" == "99.9999981"      # enough decimals: never rounded up to 100
    assert 99.99 < yield_stat(ALL20, 13.5, 1.0, 1.0, 13.5 - 5.0, 13.5 + 5.0)["yield_expected_overall_pct"] < 100.0


def test_100_5():
    y = yield_stat(ALL20, 13.5, 1.8496, 1.7197, None, USL)
    assert abs(y["yield_expected_overall_pct"] - (100 - 1e6 * stats.norm.sf(5.5 / 1.8496) / 1e4)) <= 1e-9


def test_101_1():
    d = dpu_dpo_dpmo(30, 500, 4)
    assert abs(d["dpu"] - 0.06) <= 1e-4 and abs(d["dpo"] - 0.015) <= 1e-4 and abs(d["dpmo"] - 15000) <= 1e-4
    assert abs(d["z_lt"] - 2.1701) <= 1e-4 and abs(d["sigma_level"] - 3.6701) <= 1e-4 and abs(d["fpy_poisson"] - 0.9418) <= 1e-4
    z = dpu_dpo_dpmo(0, 500, 4)
    assert z["dpu"] == 0 and abs(z["dpmo_upper_95"] - 1500) <= 1e-9


def test_101_2():
    assert abs(stats.norm.isf(0.015) - 2.1701) <= 1e-4


def test_101_3():
    rule = 3 / (500 * 4)
    exact = -math.log(0.05) / (500 * 4)                    # exact one-sided 95 % Poisson bound for zero events
    assert abs(rule - exact) / exact < 0.01


def test_101_4():
    a, b = dpu_dpo_dpmo(30, 500, 4), dpu_dpo_dpmo(60, 1000, 4)
    assert abs(a["dpu"] - b["dpu"]) <= 1e-12 and abs(a["dpo"] - b["dpo"]) <= 1e-12


def test_101_5():
    d = dpu_dpo_dpmo(30, 500, 4)
    assert d["dpmo"] == d["dpo"] * 1e6


def test_102_1():
    r = rty([(100, 98), (100, 95), (100, 99)])
    assert abs(r["rty"] - 0.9217) <= 1e-4 and abs(r["rty"] - 0.92169) <= 1e-5 and abs(r["normalised_yield"] - 0.9732) <= 1e-4
    assert rty([(10, 9)])["rty"] == 0.9 and rty([(100, 98), (100, 0)])["rty"] == 0.0


def test_102_2():
    rng = np.random.default_rng(1022)
    for _ in range(300):
        f = rng.uniform(0.5, 1.0, int(rng.integers(1, 6)))
        r = rty([(1000, int(v * 1000)) for v in f])
        fp = r["fpy"]
        assert r["rty"] <= min(fp) + 1e-12 and min(fp) - 1e-12 <= r["normalised_yield"] <= max(fp) + 1e-12


def test_102_3():
    a = rty([(100, 98), (200, 150), (50, 49)])["rty"]
    b = rty([(50, 49), (100, 98), (200, 150)])["rty"]
    assert abs(a - b) <= 1e-15


def test_102_4():
    r = rty([(200, 190), (190, 171), (171, 163)])
    assert r["fpy"] == [190 / 200, 171 / 190, 163 / 171]


def test_102_5():
    r = rty([(100, 90)])                             # a unit reworked and accepted is not first-pass good: only first_pass_good counts
    assert r["fpy"] == [0.9]
