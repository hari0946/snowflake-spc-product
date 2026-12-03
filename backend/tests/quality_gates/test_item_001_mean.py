"""Quality gates for item [1] Mean. One test function per gate: test_1_<gate>."""
import asyncio
import statistics
from datetime import datetime

import numpy as np
import pytest

from app.services import basic_stats as svc
from app.spc.basic_stats import mean
from app.spc.prepare import prepare_measurements
from tests.fakes import FakeRepo, measurements_frame

READINGS = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_1_1():
    x = np.array(READINGS, dtype=float)
    assert x.sum() == 135.0 and len(x) == 10
    assert abs(mean(READINGS) - 13.5000) <= 1e-9


def test_1_2():
    assert abs(mean([v + 1000 for v in READINGS]) - 1013.5) <= 1e-9
    assert abs(mean([v * 25.4 for v in READINGS]) - 342.9) <= 1e-9
    rng = np.random.default_rng(1)
    shuffled = rng.permutation(READINGS)
    assert abs(mean(shuffled) - 13.5) <= 1e-9


def test_1_3():
    rng = np.random.default_rng(20260101)
    x = rng.normal(50.0, 10.0, 1_000_000)
    got = mean(x)
    for oracle in (float(np.mean(x)), statistics.fmean(x.tolist())):
        assert abs(got - oracle) / abs(oracle) < 1e-12


def test_1_4():
    assert abs(mean([1e9 + 0.1, 1e9 + 0.2, 1e9 + 0.3]) - (1e9 + 0.2)) <= 1e-6  # float64 spacing at 1e9 is 1.2e-7


def test_1_5():
    # (12, 15, 99 excluded) -> 13.5, n_excluded = 1
    f = measurements_frame([12, 15, 99])
    p = prepare_measurements(f, [192], [f["MEASUREMENT_ID"].iloc[2]], "column")
    assert p.counts.n_excluded == 1
    assert abs(mean(p.frame["VALUE"].to_numpy()) - 13.5) <= 1e-9
    # bad QUALITY row and NULL value are dropped and counted
    g = measurements_frame([12, 15, 77, 0])
    g.loc[2, "QUALITY"] = 0
    g.loc[3, "VALUE"] = np.nan
    q = prepare_measurements(g, [192], [], "column")
    assert q.counts.n_excluded == 1 and q.counts.n_null == 1
    assert abs(mean(q.frame["VALUE"].to_numpy()) - 13.5) <= 1e-9


def _service_mean(monkeypatch, **overrides):
    fake = FakeRepo(monkeypatch, values=READINGS)
    fake.parameter_overrides = overrides
    out = asyncio.run(svc.mean_of_parameter(1, datetime(2026, 1, 1), datetime(2026, 1, 2), "M1", "P1"))
    return out.data


def test_1_6(monkeypatch):
    assert _service_mean(monkeypatch, TARGET=13.0)["deviation_from_target"] == 0.5
    d = _service_mean(monkeypatch, TARGET=None)
    assert d["deviation_from_target"] is None and d["target"] is None
