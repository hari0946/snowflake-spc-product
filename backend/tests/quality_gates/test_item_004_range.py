"""Quality gates for item [4] Range."""
import numpy as np

from app.spc.basic_stats import range_stat, ranges_by_subgroup, split_by_key, COARSE_RANGE_HINT

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)
SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_4_1():
    assert range_stat(R).range == 5.0
    assert [range_stat(g).range for g in SG] == [4, 4, 4, 4]
    assert range_stat((7, 7, 7)).range == 0.0


def test_4_2():
    assert range_stat((-5, 3, 0)).range == 8.0
    rng = np.random.default_rng(42)
    for _ in range(10000):
        assert range_stat(rng.normal(0, 3, int(rng.integers(2, 12)))).range >= 0.0


def test_4_3():
    rng = np.random.default_rng(43)
    for _ in range(200):
        x = rng.normal(0, 3, 6)
        r = range_stat(x).range
        assert abs(range_stat(x + 123.4).range - r) <= 1e-9
        assert abs(range_stat(x * 7.5).range - 7.5 * r) <= 1e-9
        assert abs(range_stat(rng.permutation(x)).range - r) <= 1e-12


def test_4_4():
    rng = np.random.default_rng(44)
    for _ in range(1000):
        x = rng.normal(0, 3, int(rng.integers(2, 12)))
        assert abs(range_stat(x).range - float(np.ptp(x))) <= 1e-12
    flat = [v for g in SG for v in g]
    keys = [i for i, g in enumerate(SG) for _ in g]
    res = ranges_by_subgroup(flat, keys)
    assert [g.range for g in res.groups] == [float(np.ptp(g)) for g in SG]
    assert [float(np.ptp(g)) for g in split_by_key(flat, keys)] == [4.0] * 4


def _groups(n_zero):
    vals, keys = [], []
    for i in range(8):
        vals += [5.0, 5.0] if i < n_zero else [5.0, 6.0]
        keys += [i, i]
    return vals, keys


def test_4_5():
    assert ranges_by_subgroup(*_groups(3)).hint == COARSE_RANGE_HINT
    assert ranges_by_subgroup(*_groups(2)).hint is None
