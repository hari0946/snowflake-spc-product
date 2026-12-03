"""Quality gates for item [42] I chart (individuals)."""
import numpy as np

from app.spc.charts_variables import i_chart_individuals
from app.spc.prepare import prepare_measurements
from app.spc.subgroups import fixed_limits_phase_ii
from tests.fakes import measurements_frame

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_42_1():
    r = i_chart_individuals(R)
    assert abs(r.cl - 13.5) <= 1e-4 and abs(r.mrbar - 2.5556) <= 1e-4 and abs(r.sigma - 2.2648) <= 1e-4
    assert abs(r.ucl - 20.2944) <= 1e-4 and abs(r.lcl - 6.7056) <= 1e-4
    assert abs(13.5 + 3 * 2.5556 / 1.128 - 20.2967) <= 5e-4 and abs(r.ucl - 20.2967) > 1e-3     # rounded 1.128 must not appear


def test_42_2():
    r = i_chart_individuals(R)
    assert fixed_limits_phase_ii([20.30, 20.29], r.ucl, r.lcl) == ["high", None]


def test_42_3():
    x = R + [40]
    mean_mr = i_chart_individuals(x, "mr")
    med = i_chart_individuals(x, "median_mr")
    assert abs(med.sigma - float(np.median(np.abs(np.diff(x)))) / 0.954) <= 1e-12
    assert med.ucl - med.lcl < mean_mr.ucl - mean_mr.lcl


def test_42_4():
    x = np.array(R, float)
    mrbar = np.mean(np.abs(np.diff(x)))
    sigma = mrbar / (2 / np.sqrt(np.pi))
    r = i_chart_individuals(R)
    assert abs(r.ucl - (x.mean() + 3 * sigma)) <= 1e-12 and abs(r.lcl - (x.mean() - 3 * sigma)) <= 1e-12


def test_42_5():
    f = measurements_frame(R).sample(frac=1.0, random_state=5).reset_index(drop=True)
    vals = prepare_measurements(f, [192], [], "column").frame["VALUE"].to_numpy()
    a, b = i_chart_individuals(vals), i_chart_individuals(R)
    assert (a.cl, a.ucl, a.lcl, a.sigma) == (b.cl, b.ucl, b.lcl, b.sigma)
