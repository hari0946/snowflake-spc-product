"""Quality gates for item [23] Sequential subgroups."""
import numpy as np
import pandas as pd
import pytest

from app.errors import InsufficientData
from app.spc.prepare import prepare_measurements
from app.spc.subgroups import sequential_subgroups
from tests.fakes import measurements_frame


def _run(N, n):
    ids = list(range(1, N + 1))
    t = pd.date_range("2026-01-01", periods=N, freq="min")
    return sequential_subgroups(ids, t, [float(i) for i in ids], n)


def test_23_1():
    r = _run(23, 5)
    assert r.k == 4 and r.n_leftover == 3
    assert [s.values for s in r.subgroups] == [[float(v) for v in range(a, a + 5)] for a in (1, 6, 11, 16)]
    assert r.leftover_measurement_ids == [21, 22, 23]
    e = _run(20, 5)
    assert e.k == 4 and e.n_leftover == 0 and isinstance(e.k, int)


def test_23_2():
    rng = np.random.default_rng(232)
    for _ in range(300):
        n = int(rng.integers(2, 8))
        N = int(rng.integers(n, 80))
        r = _run(N, n)
        flat = [v for s in r.subgroups for v in s.values] + [float(i) for i in r.leftover_measurement_ids]
        assert flat == [float(i) for i in range(1, N + 1)]


def test_23_3():
    with pytest.raises(InsufficientData):
        _run(4, 5)
    assert _run(5, 5).k == 1


def test_23_4():
    rng = np.random.default_rng(234)
    for _ in range(1000):
        n = int(rng.integers(2, 10))
        N = int(rng.integers(n, 120))
        r = _run(N, n)
        assert r.k * n + r.n_leftover == N
        assert r.leftover_measurement_ids == list(range(N - r.n_leftover + 1, N + 1))   # the newest, reported


def test_23_5():
    f = measurements_frame(list(range(1, 21)))
    f["MACHINE_ID"] = ["M1", "M2"] * 10                      # two machines interleaved
    p = prepare_measurements(f, [192], [], "size", size=5).frame
    for _, g in p.groupby("SUBGROUP_ID"):
        assert g["MACHINE_ID"].nunique() == 1
