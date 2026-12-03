"""Quality gates for item [25] Grand mean and average spread."""
import numpy as np

from app.spc.basic_stats import weighted_grand_mean
from app.spc.subgroups import grand_mean_and_average_spread as gmas

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_25_1():
    r = gmas(SG)
    assert r.k == 4 and r.n == 5
    assert abs(r.xbarbar - 13.5) <= 1e-4 and abs(r.rbar - 4.0) <= 1e-4 and abs(r.sbar - 1.5811) <= 1e-4
    assert r.is_trial is True


def test_25_2():
    r = gmas([np.full(3, 10.0), np.full(5, 12.0), np.full(2, 14.0)])
    assert abs(r.xbarbar - 11.8) <= 1e-9 and r.rbar is None


def test_25_3():
    raw = np.mean([v for g in SG for v in g])
    assert abs(gmas(SG).xbarbar - raw) <= 1e-12 and abs(gmas(SG).xbarbar - weighted_grand_mean(SG).grand_mean) <= 1e-12
    rng = np.random.default_rng(253)
    for _ in range(100):
        gs = [rng.normal(10, 2, 4) for _ in range(6)]
        assert abs(gmas(gs).xbarbar - np.mean(np.concatenate(gs))) <= 1e-12


def test_25_4():
    full, part = gmas(SG), gmas(SG[:3])
    assert full.k == 4 and part.k == 3
    ref = SG[:3]
    assert abs(part.xbarbar - np.mean([np.mean(g) for g in ref])) <= 1e-12
    assert abs(part.rbar - np.mean([np.ptp(g) for g in ref])) <= 1e-12
    assert abs(part.sbar - np.mean([np.std(g, ddof=1) for g in ref])) <= 1e-12


def test_25_5():
    baseline = gmas(SG)
    phase2 = SG + [(30, 31, 32, 33, 34)]                   # new subgroups arrive after the freeze
    again = gmas(phase2[:4])                                # the baseline is still the first four
    assert (again.xbarbar, again.rbar, again.sbar) == (baseline.xbarbar, baseline.rbar, baseline.sbar)
