"""Quality gates for item [17] Pooled standard deviation."""
import numpy as np

from app.spc import constants
from app.spc.basic_stats import pooled_standard_deviation as pooled
from app.spc.basic_stats import sample_standard_deviation as sd

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def _with_sd(n, s, seed):
    x = np.random.default_rng(seed).normal(size=n)
    return (x - x.mean()) / x.std(ddof=1) * s


def _gate1_groups():
    return [_with_sd(n, s, i) for i, (n, s) in enumerate(zip((4, 5, 6, 5), (1.8257, 1.5811, 1.8708, 1.5811)))]


def test_17_1():
    g = _gate1_groups()
    r = pooled(g)
    assert abs(sum((len(a) - 1) * sd(a) ** 2 for a in g) - 47.5) <= 2e-3
    assert r.df == 16 and abs(r.s_pooled - 1.7230) <= 1e-3 and abs(r.sigma_unbiased - 1.7501) <= 1e-3


def test_17_2():
    assert abs(pooled(SG).s_pooled - 1.5811) <= 1e-4
    rng = np.random.default_rng(172)
    for _ in range(200):
        gs = [rng.normal(0, 2, 6) for _ in range(5)]
        assert abs(pooled(gs).s_pooled - np.sqrt(np.mean([sd(g) ** 2 for g in gs]))) <= 1e-12


def test_17_3():
    g = _gate1_groups()
    plain = float(np.mean([sd(a) for a in g]))
    assert abs(pooled(g).s_pooled - plain) > 1e-3
    assert abs(pooled(g).s_pooled - np.sqrt(sum((len(a) - 1) * sd(a) ** 2 for a in g) / 16)) <= 1e-12


def test_17_4():
    rng = np.random.default_rng(174)
    for _ in range(200):
        gs = [rng.normal(0, 2, int(rng.integers(2, 8))) for _ in range(5)]
        r = pooled(gs)
        ss = [sd(a) for a in gs]
        assert min(ss) - 1e-12 <= r.s_pooled <= max(ss) + 1e-12
        assert r.df == sum(len(a) - 1 for a in gs)


def test_17_5():
    r = pooled(_gate1_groups())
    assert r.c4 == constants.c4_exact(17) and abs(r.c4 - constants.c4(17)) <= 1e-9
    assert abs(r.c4 - constants.c4(5)) > 0.01                      # not c4 of one subgroup
