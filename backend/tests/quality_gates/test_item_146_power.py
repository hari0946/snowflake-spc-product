"""Quality gates for item [146] Power and sample size."""
import math

import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower

from app.spc.inference import power_and_sample_size as pw


def test_146_1():
    za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
    assert abs(za - 1.95996) <= 1e-5 and abs(zb - 0.84162) <= 1e-5
    r = pw("two_sample", 1.5, 1.0)
    assert abs(r["n_per_group_raw"] - 35.32) <= 1e-2 and r["n_per_group_normal"] == 36 and r["n_per_group_exact"] == 37
    assert abs(2 * ((1.96 + 0.84) * 1.5) ** 2 - 35.28) <= 1e-2 and math.ceil(35.28) == 36


def test_146_2():
    ref = TTestIndPower().solve_power(effect_size=1.0 / 1.5, alpha=0.05, power=0.8)
    assert math.ceil(ref) == pw("two_sample", 1.5, 1.0)["n_per_group_exact"]
    rng = np.random.default_rng(1462)
    for _ in range(20):
        sigma, delta, power = rng.uniform(0.5, 3), rng.uniform(0.5, 3), rng.uniform(0.6, 0.95)
        n = pw("two_sample", sigma, delta, power=power)["n_per_group_exact"]
        assert abs(math.ceil(TTestIndPower().solve_power(effect_size=delta / sigma, alpha=0.05, power=power)) - n) <= 1


def test_146_3():
    n = lambda s, d, p: pw("two_sample", s, d, power=p)["n_per_group_exact"]
    assert n(1.0, 1.0, 0.8) < n(2.0, 1.0, 0.8) < n(3.0, 1.0, 0.8)
    assert n(1.0, 0.5, 0.8) > n(1.0, 1.0, 0.8) > n(1.0, 2.0, 0.8)
    assert n(1.0, 1.0, 0.7) < n(1.0, 1.0, 0.8) < n(1.0, 1.0, 0.9)


def test_146_4():
    r = pw("two_sample", 1.5, 1.0)
    assert r["n_per_group_raw"] != r["n_per_group_normal"] and r["n_per_group_normal"] == math.ceil(r["n_per_group_raw"])          # ceil, never round
    assert pw("two_sample", 1.0, 1.0, power=0.8)["n_per_group_raw"] == pw("two_sample", 1.0, 1.0, power=0.8)["n_per_group_raw"]
    x = pw("two_sample", 1.0, 0.4)                                            # raw 98.1 would round down to 98; ceil gives 99
    assert x["n_per_group_normal"] == math.ceil(x["n_per_group_raw"])


def test_146_5():
    r = pw("two_sample", 1.5, 4.5)
    assert abs(r["n_per_group_raw"] - 2 * ((1.95996 + 0.84162) / 3) ** 2) <= 1e-3 and r["n_per_group_normal"] == 2 and r["n_per_group_exact"] == 4
