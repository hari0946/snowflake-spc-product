"""Quality gates for item [54] Zone chart."""
import numpy as np
import pytest

from app.spc.charts_variables import zone_chart, zone_chart_arl


def test_54_1():
    a = zone_chart([0.5, 1.4, 1.8, 2.4], 0.0, 1.0)
    assert [p.weight for p in a] == [1, 2, 2, 4] and [p.score for p in a] == [1, 3, 5, 9]
    assert [p.signal for p in a] == [False, False, False, True]
    b = zone_chart([0.5, 1.4, -0.2, 2.4], 0.0, 1.0)
    assert [p.score for p in b] == [1, 3, 1, 4] and not any(p.signal for p in b)


def test_54_2():
    for z, w in ((1.0, 2), (2.0, 4), (3.0, 8)):
        assert zone_chart([z], 0.0, 1.0)[0].weight == w


def test_54_3():
    p = zone_chart([1.5, 0.0, 1.5], 0.0, 1.0)
    assert p[1].side == "above" and p[1].weight == 1 and p[2].score == 2 + 1 + 2        # CL keeps the previous side, scores wC
    q = zone_chart([-1.5, 0.0, -1.5], 0.0, 1.0)
    assert q[1].side == "below" and q[2].score == 2 + 1 + 2


def test_54_4():
    a = zone_chart([1.4, 1.4], 0.0, 1.0)
    b = zone_chart([1.4, 1.4], 0.0, 1.0, weights=(1, 3, 5, 9))
    assert a[1].score != b[1].score          # custom weights change scores
    # the exact Markov ARL and a seeded simulation agree with each other
    sim = np.random.default_rng(544)
    lengths = []
    for _ in range(300):
        x = sim.standard_normal(3000)
        sig = [i for i, p in enumerate(zone_chart(x, 0.0, 1.0)) if p.signal]
        lengths.append(sig[0] + 1 if sig else 3000)
    assert abs(np.mean(lengths) - zone_chart_arl()) / zone_chart_arl() < 0.15


def test_54_4_arl():
    assert 36 <= zone_chart_arl() <= 44                       # in-control ARL of the 1-2-4-8 chart (signal at score >= 8) is about 40
    sim = np.random.default_rng(5441)
    lengths = []
    for _ in range(400):
        x = sim.standard_normal(1500)
        sig = [i for i, p in enumerate(zone_chart(x, 0.0, 1.0)) if p.signal]
        lengths.append(sig[0] + 1 if sig else 1500)
    assert 36 <= np.mean(lengths) <= 44


def _reference(x, w=(1, 2, 4, 8), thr=8):
    out, prev, score = [], None, 0
    for v in x:
        a = abs(v)
        k = 0 if a < 1 else 1 if a < 2 else 2 if a < 3 else 3
        side = "a" if v > 0 else "b" if v < 0 else (prev or "a")
        score = w[k] if (prev is None or side != prev or score == 0) else score + w[k]
        sig = score >= thr
        out.append((score, sig))
        if sig:
            prev, score = None, 0
        else:
            prev = side
    return out


def test_54_5():
    rng = np.random.default_rng(545)
    for _ in range(1000):
        x = rng.normal(0, 1.2, 30)
        got = [(p.score, p.signal) for p in zone_chart(x, 0.0, 1.0)]
        assert got == _reference(x)
