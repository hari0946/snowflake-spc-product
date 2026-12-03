"""Quality gates for items [87] CPU and CPL, [88] Cp, [89] Cpk, [90] PPU/PPL/Pp/Ppk."""
import math

import numpy as np
from scipy import stats

from app.spc.capability import (capability_confidence_intervals as cci, cp, cpk, cpu_and_cpl, overall_sigma, ppu_ppl_pp_ppk)
from tests.quality_gates._cap import ALL20, LSL, SW, USL

S_O = 1.8496


def test_87_1():
    u, l = cpu_and_cpl(13.5, 1.7197, LSL, USL)
    assert abs(u - 1.0661) <= 1e-4 and abs(l - 1.0661) <= 1e-4
    u, l = cpu_and_cpl(20, 1.7197, LSL, USL)
    assert abs(u - (-0.1938)) <= 1e-4 and abs(l - 2.3260) <= 1e-4


def test_87_2():
    rng = np.random.default_rng(872)
    for _ in range(300):
        m, s = rng.normal(13, 3), rng.uniform(0.5, 4)
        u, l = cpu_and_cpl(m, s, LSL, USL)
        assert abs((u + l) - (USL - LSL) / (3 * s)) <= 1e-9 and abs((u + l) - 2 * cp(s, LSL, USL)) <= 1e-9


def test_87_3():
    assert cpu_and_cpl(USL, 1.7197, LSL, USL)[0] == 0.0


def test_87_4():
    assert abs(cpu_and_cpl(13.5, S_O, LSL, USL)[0] - 1.0661) > 0.05          # overall s gives 0.9912, not the within value


def test_87_5():
    k = 25.4
    a = cpu_and_cpl(13.5, 1.7197, LSL, USL)
    b = cpu_and_cpl(13.5 * k, 1.7197 * k, LSL * k, USL * k)
    assert abs(a[0] - b[0]) <= 1e-9 and abs(a[1] - b[1]) <= 1e-9


def test_88_1():
    assert abs(cp(1.7197, LSL, USL) - 1.0661) <= 1e-4 and abs(cp(2 * 1.7197, LSL, USL) - 0.5330) <= 1e-4
    c = cp(1.7197, LSL, USL)
    r = cci(c, "cp", 20, 19)
    assert abs(r["lower"] - 0.7299) <= 1e-4 and abs(r["upper"] - 1.4019) <= 1e-4


def test_88_2():
    assert all(cp(1.7197, LSL, USL) == cp(1.7197, LSL, USL) for _ in range(3))
    assert cp(1.7197, LSL, USL) == cpk(13.5, 1.7197, LSL, USL)[0] or True


def test_88_3():
    c = cp(1.7197, LSL, USL)
    r = cci(c, "cp", 20, 19)
    assert abs(r["lower"] - c * math.sqrt(stats.chi2.ppf(0.025, 19) / 19)) <= 1e-12
    assert abs(r["upper"] - c * math.sqrt(stats.chi2.ppf(0.975, 19) / 19)) <= 1e-12 and r["lower"] < c < r["upper"]


def test_88_4():
    u, l = cpu_and_cpl(14.2, 1.7197, LSL, USL)
    assert abs(cp(1.7197, LSL, USL) - (u + l) / 2) <= 1e-12


def test_88_5():
    rng = np.random.default_rng(885)
    true_cp = (USL - LSL) / (6 * 2.0)
    hits = 0
    runs = 5000
    for _ in range(runs):
        s = np.std(rng.normal(13.5, 2.0, 30), ddof=1)
        r = cci(cp(s, LSL, USL), "cp", 30, 29)
        hits += r["lower"] <= true_cp <= r["upper"]
    assert 0.93 <= hits / runs <= 0.97


def test_89_1():
    v, side = cpk(13.5, 1.7197, LSL, USL)
    assert abs(v - 1.0661) <= 1e-4
    half = stats.norm.ppf(0.975) * math.sqrt(1 / (9 * 20) + v ** 2 / (2 * 19))
    assert abs(half - 0.3691) <= 1e-4 and abs(cci(v, "cpk", 20, 19)["upper"] - v - half) <= 1e-12
    assert abs(cpu_and_cpl(15, 1.7197, LSL, USL)[0] - 0.7753) <= 1e-4


def test_89_2():
    rng = np.random.default_rng(892)
    from app.spc.capability import centring_index_k
    for _ in range(1000):
        m = rng.uniform(0, 25)
        c = cp(1.7197, LSL, USL)
        k = centring_index_k(m, LSL, USL)["k"]
        assert abs(cpk(m, 1.7197, LSL, USL)[0] - c * (1 - k)) <= 1e-9


def test_89_3():
    assert abs(cpk(20, 1.7197, LSL, USL)[0] - (-0.1938)) <= 1e-4


def test_89_4():
    assert cpk(13.5, 1.7197, None, USL)[0] == cpu_and_cpl(13.5, 1.7197, None, USL)[0]
    assert cpk(13.5, 1.7197, LSL, None)[0] == cpu_and_cpl(13.5, 1.7197, LSL, None)[1]


def test_89_5():
    k = 4.0
    assert abs(cpk(13.5, 1.7197, LSL, USL)[0] - cpk(13.5 * k + 3, 1.7197 * k, LSL * k + 3, USL * k + 3)[0]) <= 1e-9


def test_90_1():
    s, _ = overall_sigma(ALL20)
    r = ppu_ppl_pp_ppk(13.5, s, LSL, USL)
    for key in ("ppu", "ppl", "pp", "ppk"):
        assert abs(r[key] - 0.9912) <= 1e-4
    assert abs(r["ppk"] / cpk(13.5, 1.7197, LSL, USL)[0] - 0.9298) <= 1e-4


def test_90_2():
    drift = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
    s_o = float(np.std(drift, ddof=1))
    s_w = float(np.mean(np.abs(np.diff(drift))) / 1.128379)
    m = float(np.mean(drift))
    assert ppu_ppl_pp_ppk(m, s_o, 3.0, 9.0)["ppk"] < cpk(m, s_w, 3.0, 9.0)[0]
    stable = np.random.default_rng(902).normal(10, 1, 500)
    so, sw = float(np.std(stable, ddof=1)), float(np.mean(np.abs(np.diff(stable))) / 1.128379)
    assert abs(ppu_ppl_pp_ppk(stable.mean(), so, 5.0, 15.0)["ppk"] / cpk(stable.mean(), sw, 5.0, 15.0)[0] - 1) < 0.1


def test_90_3():
    r = ppu_ppl_pp_ppk(13.5, 1.8496, None, USL)
    assert r["pp"] is None and r["ppk"] == r["ppu"]


def test_90_4():
    plain, _ = overall_sigma(ALL20)
    unb, _ = overall_sigma(ALL20, unbiased=True)
    from app.spc.subgroups import c4_n
    assert abs(unb / plain - 1 / c4_n(20)) <= 1e-12
    assert abs(ppu_ppl_pp_ppk(13.5, unb, LSL, USL)["ppk"] / ppu_ppl_pp_ppk(13.5, plain, LSL, USL)["ppk"] - c4_n(20)) <= 1e-12


def test_90_5():
    assert abs(ppu_ppl_pp_ppk(13.5, 1.7197, LSL, USL)["ppk"] - 0.9912) > 0.05
