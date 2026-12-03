"""Quality gates for item [214] Logic: Attribute chart sample size."""
import math

import numpy as np

from app.spc.charts_attribute import c_chart, exact_probability_limits as exact, p_chart
from app.spc.logic import attribute_chart_sample_size as asz


def test_214_1():
    a = asz("binomial", 0.05, [100])
    assert a["expected_count_min"] == 5.0 and a["status"] == "adequate" and a["recommended_n_for_lcl"] == 172 and abs(9 * 0.95 / 0.05 - 171) <= 1e-9
    b = asz("binomial", 0.004, [100])
    assert abs(b["expected_count_min"] - 0.4) <= 1e-12 and b["status"] == "inadequate" and b["recommended_chart"] == "G" and b["n_for_half_chance"] == 173 and b["n_for_expected_5"] == 1250
    c = asz("poisson", 4.0, [1])
    assert c["status"] == "marginal" and c["recommended_chart"] == "exact limits" and exact("poisson", 4.0).ucl == 11


def test_214_2():
    s = lambda e: asz("binomial", e / 100, [100])["status"]
    assert (s(5.0), s(4.99), s(1.0), s(0.99)) == ("adequate", "marginal", "marginal", "inadequate")


def test_214_3():
    n = asz("binomial", 0.05, [100])["recommended_n_for_lcl"]
    assert p_chart([5] * 3, [n] * 3, pbar=0.05).lcl[0] > 0 and p_chart([5] * 3, [n - 1] * 3, pbar=0.05).lcl[0] == 0.0
    bound = round(9 * 0.95 / 0.05, 9)                                     # 171 (float noise rounded away)
    assert n > bound and not (n - 1) > bound


def test_214_4():
    assert asz("binomial", 0.05, [100])["status"] == "adequate" and asz("poisson", 5.0, [1])["status"] == "adequate"
    assert asz("poisson", 0.4, [1])["status"] == "inadequate" and asz("poisson", 0.4, [1])["share_zero_samples"] == float(np.exp(-0.4))
    assert asz("binomial", 0.05, [100])["share_zero_samples"] == 0.95 ** 100
    assert c_chart([4, 4, 4], cbar=4.0).lcl_is_clamped is True


def test_214_5():
    sizes = list(range(10, 110, 10)) + [500]
    r = asz("binomial", 0.05, sizes)
    assert abs(r["n_min"] - float(np.percentile(sizes, 10))) <= 1e-12 and abs(r["expected_count_min"] - r["n_min"] * 0.05) <= 1e-12
