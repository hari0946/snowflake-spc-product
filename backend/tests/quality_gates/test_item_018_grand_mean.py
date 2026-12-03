"""Quality gates for item [18] Weighted grand mean."""
import numpy as np

from app.spc.basic_stats import weighted_grand_mean as gm

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def _grp(n, m):
    return np.full(n, float(m))


def test_18_1():
    r = gm([_grp(3, 10), _grp(5, 12), _grp(2, 14)])
    assert abs(r.grand_mean - 11.8) <= 1e-4 and abs(r.unweighted_mean_of_means - 12.0) <= 1e-4
    assert abs(r.grand_mean - r.unweighted_mean_of_means) > 0.1


def test_18_2():
    assert abs(gm(SG).grand_mean - np.mean([v for g in SG for v in g])) <= 1e-9
    rng = np.random.default_rng(182)
    for _ in range(200):
        gs = [rng.normal(10, 2, int(rng.integers(1, 9))) for _ in range(6)]
        assert abs(gm(gs).grand_mean - np.mean(np.concatenate(gs))) <= 1e-9


def test_18_3():
    r = gm(SG)
    assert abs(r.grand_mean - 13.5) <= 1e-4 and abs(r.unweighted_mean_of_means - 13.5) <= 1e-4


def test_18_4():
    assert abs(gm([_grp(3, 10), _grp(5, 12), _grp(1, 20)]).grand_mean - 110 / 9) <= 1e-4
    assert abs(gm([_grp(3, 10), _grp(5, 12), _grp(1, 20)]).grand_mean - 12.2222) <= 1e-4


def test_18_5():
    rng = np.random.default_rng(185)
    for _ in range(200):
        gs = [rng.normal(10, 2, int(rng.integers(1, 9))) for _ in range(5)]
        ms = [g.mean() for g in gs]
        assert min(ms) - 1e-12 <= gm(gs).grand_mean <= max(ms) + 1e-12
