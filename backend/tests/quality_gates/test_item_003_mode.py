"""Quality gates for item [3] Mode."""
import numpy as np

from app.spc.basic_stats import mode

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_3_1():
    m = mode(R)
    assert m.modes == [12.0, 13.0, 14.0, 15.0] and m.is_multimodal is True
    assert m.display_mode == 12.0 and m.mode_share == 0.2 and m.n_distinct == 6
    assert m.mode_count == 2


def test_3_2():
    m = mode((1, 2, 3))
    assert m.modes == [] and m.display_mode is None
    s = mode((7, 7, 7))
    assert s.modes == [7.0] and s.mode_share == 1.0


def test_3_3():
    m = mode((12.04, 11.96, 12.01), resolution=0.1)
    assert m.modes == [12.0] and m.mode_count == 3
    k = mode((0.1 + 0.2, 0.3), resolution=0.1)
    assert k.mode_count == 2 and k.n_distinct == 1


def test_3_4():
    rng = np.random.default_rng(34)
    for _ in range(200):
        x = rng.integers(0, 6, 30).astype(float)
        m = mode(x)
        assert m.modes == sorted(m.modes)
        if m.modes:
            assert m.display_mode == m.modes[0]


def test_3_5():
    rng = np.random.default_rng(35)
    for _ in range(200):
        x = rng.integers(0, 8, 40).astype(float)
        vals, counts = np.unique(x, return_counts=True)
        assert int(counts.sum()) == len(x)
        m = mode(x)
        assert m.mode_share == m.mode_count / m.n
