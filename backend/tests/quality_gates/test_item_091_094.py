"""Quality gates for items [91] Cpm, [92] Cpmk, [93] Cr, [94] K."""
import math

import numpy as np

from app.spc.capability import (capability_ratio_cr, centring_index_k, cp, cpk, cpm_taguchi, cpmk, ppu_ppl_pp_ppk)
from tests.quality_gates._cap import LSL, USL

T = 13.0


def test_91_1():
    tau_o, tau_w = math.sqrt(1.8496 ** 2 + 0.25), math.sqrt(1.7197 ** 2 + 0.25)
    assert abs(tau_o - 1.9160) <= 1e-4 and abs(tau_w - 1.7909) <= 1e-4
    assert abs(cpm_taguchi(13.5, 1.8496, T, LSL, USL) - 0.9569) <= 1e-4 and abs(cpm_taguchi(13.5, 1.7197, T, LSL, USL) - 1.0237) <= 1e-4
    assert abs(cpm_taguchi(13.5, 1.8496, 13.5, LSL, USL) - 0.9912) <= 1e-4


def test_91_2():
    a, b = cpm_taguchi(13.5, 1.8496, T, LSL, USL), cpm_taguchi(13.5, 1.7197, T, LSL, USL)
    assert a != b and a < b


def test_91_3():
    rng = np.random.default_rng(913)
    for _ in range(500):
        m, s, t = rng.uniform(5, 20), rng.uniform(0.5, 4), rng.uniform(9, 17)
        assert cpm_taguchi(m, s, t, LSL, USL) <= cp(s, LSL, USL) + 1e-12
    assert abs(cpm_taguchi(13.5, 1.8, 13.5, LSL, USL) - cp(1.8, LSL, USL)) <= 1e-12


def test_91_4():
    x = np.random.default_rng(914).normal(13.5, 2, 50)
    n, t = len(x), T
    tau2 = ((x - t) ** 2).sum() / (n - 1)
    rel = x.var(ddof=1) + (x.mean() - t) ** 2 * n / (n - 1)
    assert abs(tau2 - rel) <= 1e-9                                           # exact relation of the (N-1) form
    approx = x.var(ddof=1) + (x.mean() - t) ** 2                             # the product's form: tau^2 = s^2 + (mean - T)^2
    assert abs(tau2 - approx) / tau2 < 0.05                                  # they agree within the stated approximation


def test_91_5():
    a = cpm_taguchi(13.5, 1.8, T, LSL, USL)
    b = cpm_taguchi(2 * T - 13.5, 1.8, T, LSL, USL)
    assert abs(a - b) <= 1e-12


def test_92_1():
    assert abs(cpmk(13.5, 1.5811, T, LSL, USL) - 1.1055) <= 1e-4 and abs(cpmk(13.5, 1.8496, T, LSL, USL) - 0.9569) <= 1e-4
    assert abs(cpmk(13.5, 1.8496, T, LSL, USL) - cpm_taguchi(13.5, 1.8496, T, LSL, USL)) <= 1e-4


def test_92_2():
    rng = np.random.default_rng(922)
    for _ in range(500):
        m, s, t = rng.uniform(8.5, 18.5), rng.uniform(0.5, 4), rng.uniform(9, 17)   # mean inside the spec (outside it Cpmk can exceed a negative Ppk)
        c = cpmk(m, s, t, LSL, USL)
        assert c <= cpm_taguchi(m, s, t, LSL, USL) + 1e-12 and c <= ppu_ppl_pp_ppk(m, s, LSL, USL)["ppk"] + 1e-12


def test_92_3():
    rng = np.random.default_rng(923)
    for _ in range(100):
        m, s, t = rng.uniform(5, 20), rng.uniform(0.5, 4), rng.uniform(9, 17)
        assert abs(cpmk(m, s, t, LSL, USL) - min(USL - m, m - LSL) / (3 * math.sqrt(s ** 2 + (m - t) ** 2))) <= 1e-12


def test_92_4():
    assert cpmk(21.0, 1.5, T, LSL, USL) < 0


def test_92_5():
    assert abs(cpmk(13.5, 1.5, T, None, USL) - (USL - 13.5) / (3 * math.sqrt(1.5 ** 2 + 0.25))) <= 1e-12
    assert abs(cpmk(13.5, 1.5, T, LSL, None) - (13.5 - LSL) / (3 * math.sqrt(1.5 ** 2 + 0.25))) <= 1e-12


def test_93_1():
    assert abs(capability_ratio_cr(1.7197, LSL, USL) - 0.9380) <= 1e-4 and abs(1 / cp(1.7197, LSL, USL) - 0.9380) <= 1e-4
    assert abs(capability_ratio_cr(1.375, LSL, USL) - 0.75) <= 1e-9 and abs(11 / 8.25 - 4 / 3) <= 1e-9
    assert abs(0.8624 - 1 / cp(1.7197, LSL, USL)) > 0.05 and abs(0.8624 - 1 / cp(1.8496, LSL, USL)) > 0.05


def test_93_2():
    rng = np.random.default_rng(932)
    for _ in range(1000):
        s = rng.uniform(0.2, 5)
        assert abs(capability_ratio_cr(s, LSL, USL) * cp(s, LSL, USL) - 1) <= 1e-12


def test_93_3():
    pr = 1 / ppu_ppl_pp_ppk(13.5, 1.8496, LSL, USL)["pp"]
    assert abs(pr - 1.0089) <= 1e-3 and abs(pr - capability_ratio_cr(1.7197, LSL, USL)) > 0.05      # Pr never returned as Cr


def test_93_4():
    cr = capability_ratio_cr(1.7197, LSL, USL)
    assert abs(cr * 100 - 93.80) <= 1e-2


def test_93_5():
    assert abs(capability_ratio_cr(1.7197, LSL, USL) - capability_ratio_cr(1.7197 * 7, LSL * 7, USL * 7)) <= 1e-12


def test_94_1():
    k = centring_index_k(13.5, LSL, USL)
    assert k["k"] == 0.0 and (LSL + USL) / 2 == 13.5 and (USL - LSL) / 2 == 5.5
    k15 = centring_index_k(15, LSL, USL)["k"]
    assert abs(k15 - 0.2727) <= 1e-4 and abs(cp(1.7197, LSL, USL) * (1 - k15) - 0.7753) <= 1e-4
    k20 = centring_index_k(20, LSL, USL)["k"]
    assert abs(k20 - 1.1818) <= 1e-4 and abs(cpk(20, 1.7197, LSL, USL)[0] - (-0.1938)) <= 1e-4


def test_94_2():
    rng = np.random.default_rng(942)
    for _ in range(1000):
        m = rng.uniform(-5, 30)
        assert abs(cpk(m, 1.7197, LSL, USL)[0] - cp(1.7197, LSL, USL) * (1 - centring_index_k(m, LSL, USL)["k"])) <= 1e-9


def test_94_3():
    for d in (0.5, 3.0, 9.0):
        assert abs(centring_index_k(13.5 + d, LSL, USL)["k"] - centring_index_k(13.5 - d, LSL, USL)["k"]) <= 1e-12


def test_94_4():
    assert centring_index_k(USL, LSL, USL)["k"] == 1.0 and cpk(USL, 1.7197, LSL, USL)[0] == 0.0


def test_94_5():
    a = centring_index_k(14.0, 8.0, 19.0)
    assert a["k_signed"] == (14.0 - 13.5) / 5.5            # the midpoint is used, never the target; the target offset is a separate quantity
    assert 14.0 - 11.0 == 3.0
