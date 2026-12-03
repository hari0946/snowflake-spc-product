"""Quality gates for item [33] Trial limits (Phase I)."""
import numpy as np
import pytest

from app.errors import InsufficientData
from app.spc.charts import imr_limits
from app.spc.subgroups import grand_mean_and_average_spread, trial_limits_phase_i

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_33_1():
    x = R + [30]
    lim = imr_limits(np.array(x, float))
    assert abs(lim.cl - 15.0) <= 1e-3 and abs(lim.sigma * 1.128379 - 4.0) <= 1e-3
    assert abs(lim.ucl - 25.6347) <= 1e-3 and abs(lim.ucl - 25.6383) > 1e-3
    r = trial_limits_phase_i(range(11), x, [False] * 10 + [True], imr_limits)
    assert r.n_excluded == 1 and r.pass_no == 2 and r.n_used == 10
    ref = imr_limits(np.array(R, float))
    assert abs(r.ucl - ref.ucl) <= 1e-3 and abs(r.cl - 13.5) <= 1e-3


def test_33_2():
    rng = np.random.default_rng(332)
    x = np.concatenate([rng.normal(0, 1, 40), [30, 31, 32]])
    # each pass makes new points exceed: values get re-expressed so exclusions keep happening
    r = trial_limits_phase_i(range(len(x)), x, [True] * len(x), imr_limits)
    assert r.pass_no <= 3


def test_33_3():
    x = R + [30]
    r = trial_limits_phase_i(range(11), x, [False] * 11, imr_limits)
    assert r.n_excluded == 0 and r.n_used == 11 and r.baseline_status == "unstable"


def test_33_4():
    x = [10, 11, 50, 12, 13, 10, 11, 12, 13, 12]
    r = trial_limits_phase_i(range(10), x, [False, False, True] + [False] * 7, imr_limits)
    ref = imr_limits(np.array([10, 11, 12, 13, 10, 11, 12, 13, 12], float))      # MR bridges 11 -> 12
    assert abs(r.sigma - ref.sigma) <= 1e-12


def test_33_5():
    rng = np.random.default_rng(335)
    groups = [rng.normal(10, 1, 5) for _ in range(19)]
    assert grand_mean_and_average_spread(groups).is_trial is True
    assert grand_mean_and_average_spread(groups + [rng.normal(10, 1, 5)]).is_trial is False
    from app.spc.charts import LimitResult

    def narrow(v):                                    # every point lands beyond these limits, so all are excluded
        if len(v) < 2:
            raise InsufficientData(len(v), 2)
        return LimitResult(0.0, 0.5, -0.5, 1.0, "mr", len(v))

    with pytest.raises(InsufficientData):             # too few points left once the excluded ones are removed -> 422
        trial_limits_phase_i(range(4), [5.0, 6.0, 7.0, 8.0], [True] * 4, narrow)
