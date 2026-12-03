"""Quality gates for item [16] Moving range."""
import numpy as np
import pandas as pd

from app.spc import constants
from app.spc.basic_stats import moving_range
from app.spc.prepare import prepare_measurements
from tests.fakes import measurements_frame

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_16_1():
    r = moving_range(R)
    assert [v for v in r.mr[1:]] == [3, 4, 3, 1, 3, 4, 2, 1, 2]
    assert abs(sum(r.mr[1:]) - 23) <= 1e-9 and abs(r.mr_bar - 2.5556) <= 1e-4 and abs(r.sigma_mr - 2.2648) <= 1e-4
    assert abs(moving_range((10, 12)).mr_bar - 2.0) <= 1e-4


def _prepared(frame):
    return prepare_measurements(frame, [192], [], "column").frame["VALUE"].to_numpy()


def test_16_2():
    f = measurements_frame(R)
    shuffled = f.sample(frac=1.0, random_state=2).reset_index(drop=True)
    assert abs(moving_range(_prepared(shuffled)).mr_bar - moving_range(R).mr_bar) <= 1e-12
    wrong = moving_range(np.sort(np.array(R, float))).mr_bar          # sorting by value is wrong
    assert abs(wrong - moving_range(R).mr_bar) > 0.5


def test_16_3():
    f = measurements_frame([10.0, 20.0, 13.0], step_minutes=0)           # identical timestamps
    assert list(_prepared(f)) == [10.0, 20.0, 13.0]                      # ordered by MEASUREMENT_ID
    g = f.copy()
    g["MEASUREMENT_ID"] = [1002, 1001, 1000]
    assert list(_prepared(g)) == [13.0, 20.0, 10.0]
    assert moving_range(_prepared(f)).mr != moving_range(_prepared(g)).mr


def test_16_4():
    rng = np.random.default_rng(164)
    for _ in range(100):
        x = rng.normal(0, 3, 12)
        r = moving_range(x)
        assert len(r.mr[1:]) == len(x) - 1 and all(v >= 0 for v in r.mr[1:])
        assert abs(moving_range(x + 30).mr_bar - r.mr_bar) <= 1e-9
        assert abs(moving_range(x * 4).mr_bar - 4 * r.mr_bar) <= 1e-9


def test_16_5():
    assert abs(constants.d2(2) - 1.128379) <= 1e-6 and abs(constants.d2(2) - 2 / np.sqrt(np.pi)) <= 1e-10
