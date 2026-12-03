"""Quality gates for item [61] CUSUM with fast initial response."""
import numpy as np
import pandas as pd
import pytest

from app.spc.charts_time_weighted import cusum_with_fast_initial_response as fir, tabular_cusum


def _t(n):
    return pd.date_range("2026-01-01", periods=n, freq="h")


def test_61_1():
    r = fir([12, 15, 11, 14, 13], _t(5), 13.0, 1.5, 0.5, 5.0)
    assert r.c0 == 3.75 and 5 * 1.5 == 7.5
    got = list(zip(r.cusum.c_plus, r.cusum.c_minus))
    want = [(2.00, 4.00), (3.25, 1.25), (0.50, 2.50), (0.75, 0.75), (0.0, 0.0)]
    assert all(abs(a - b) <= 1e-9 and abs(c - d) <= 1e-9 for (a, c), (b, d) in zip(got, want)) and not any(r.cusum.signal)


def test_61_2():
    r = fir([18], _t(1), 13.0, 1.5, 0.5, 5.0)
    assert abs(r.cusum.c_plus[0] - 8.0) <= 1e-9 and r.cusum.signal == ["high"] and r.start_up_signal == [True]
    assert abs(tabular_cusum([18], _t(1), 13.0, 1.5, 0.5, 5.0).c_plus[0] - 4.25) <= 1e-9 and tabular_cusum([18], _t(1), 13.0, 1.5, 0.5, 5.0).signal == [None]


def test_61_3():
    rng = np.random.default_rng(613)
    x = rng.normal(13, 1.5, 60)
    a, b = fir(x, _t(60), 13.0, 1.5, 0.5, 5.0, fir_fraction=0.0).cusum, tabular_cusum(x, _t(60), 13.0, 1.5, 0.5, 5.0)
    assert a.c_plus == b.c_plus and a.c_minus == b.c_minus and a.signal == b.signal
    for bad in (1.0, 1.5, -0.1, float("nan")):
        with pytest.raises(ValueError):
            fir(x, _t(60), 13.0, 1.5, 0.5, 5.0, fir_fraction=bad)


def test_61_4():
    x = np.full(8, 13.0)                                                    # an on-target series: the head start decays to zero within a few points
    r = fir(x, _t(8), 13.0, 1.5, 0.5, 5.0).cusum
    assert r.c_plus[-1] == 0.0 and r.c_minus[-1] == 0.0 and r.c_plus[0] > r.c_plus[1] > r.c_plus[2]
    assert not any(r.signal)


def test_61_5():
    x = [13, 13, 18, 18, 18, 13, 13, 13]
    t = _t(8)
    r = fir(x, t, 13.0, 1.5, 0.5, 5.0, reset_times=[t[4] + pd.Timedelta(minutes=30)])
    assert r.cusum.restarted[5] and r.index_in_segment == [1, 2, 3, 4, 5, 1, 2, 3]
    assert abs(r.cusum.c_plus[5] - max(0.0, 13 - 13.75 + 3.75)) <= 1e-9 and abs(r.cusum.c_minus[5] - max(0.0, (13 - 0.75) - 13 + 3.75)) <= 1e-9          # the totals restart at H f
