"""Quality gates for item [34] Fixed limits (Phase II)."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from app.spc.charts import imr_limits
from app.spc.prepare import prepare_measurements
from app.spc.series import SeriesLimit, _owners
from app.spc.subgroups import fixed_limits_phase_ii
from tests.fakes import measurements_frame

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_34_1():
    lim = imr_limits(np.array(R, float))
    assert abs(lim.lcl - 6.7056) <= 1e-3 and abs(lim.ucl - 20.2944) <= 1e-3
    assert fixed_limits_phase_ii([14, 22, 13], lim.ucl, lim.lcl) == [None, "high", None]


def test_34_2():
    u, l = 20.2944, 6.7056
    assert fixed_limits_phase_ii([u], u, l, "strict") == [None]
    assert fixed_limits_phase_ii([u], u, l, "inclusive") == ["high"]
    assert fixed_limits_phase_ii([20.2945], u, l, "strict") == ["high"]
    assert fixed_limits_phase_ii([20.2945], u, l, "inclusive") == ["high"]


def _lim(i, vf, vt):
    return SeriesLimit(i, 13.5, 20.0, 7.0, 2.0, "mr", False, vf, vt)


def test_34_3():
    t0, t1 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")
    limits = [_lim(1, t0, t1), _lim(2, t1, None)]
    t = pd.Series([t0, t1 - pd.Timedelta(seconds=1), t1, t1 + pd.Timedelta(days=1)])
    assert list(_owners(t, limits)) == [0, 0, 1, 1]            # VALID_FROM <= t < VALID_TO: the switch instant is the new row
    late = pd.Series([pd.Timestamp("2026-01-15")])             # a late reading with an old timestamp
    assert list(_owners(late, limits)) == [0]


def test_34_4():
    lim = SeriesLimit(1, 13.5, 20.2944, 6.7056, 2.2648, "mr", False, None, None)
    before = dataclasses.asdict(lim)
    rng = np.random.default_rng(344)
    for _ in range(1000):
        fixed_limits_phase_ii(rng.normal(13.5, 3, 1), lim.ucl, lim.lcl)
    assert dataclasses.asdict(lim) == before


def test_34_5():
    f = measurements_frame([14, 22, 13])
    ex = [int(f["MEASUREMENT_ID"].iloc[1])]
    p = prepare_measurements(f, [192], ex, "column").frame
    assert ex[0] not in set(p["MEASUREMENT_ID"])                      # excluded point never reaches evaluation
    assert [s for s in fixed_limits_phase_ii(p["VALUE"].to_numpy(), 20.2944, 6.7056) if s] == []
