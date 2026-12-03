"""Quality gates for item [178] Rule 4: 8 in a row on one side."""
import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.series import SeriesLimit, signal_records

R4 = [{"rule_code": "R4_RUN_8", "enabled": True, "params": {}}]
CL = 13.5


def _ev(x, cl=CL, sigma=1.0):
    return [(g["point_index"], g["side"]) for g in rules.evaluate(x, cl, sigma, rules.CUSTOM, custom_rules=R4)]


def test_178_1():
    assert _ev([14, 15, 14, 16, 15, 14, 17, 14]) == [(7, "UPPER")]
    assert _ev([14, 15, 14, 16, 15, 14, 17, 13]) == []
    assert _ev([14, 15, 14, 16, 15, 14, 17, 13.5, 14]) == []
    assert _ev([14, 15, 14, 16, 15, 14, 17, 14, 15]) == [(7, "UPPER"), (8, "UPPER")]


def test_178_2():
    t = pd.Series(pd.date_range("2026-01-01", periods=12, freq="h"))
    lim = SeriesLimit(1, CL, 20.0, 7.0, 2.2, "mr", False, None, None)
    x = np.array([13.0, 13.0, 13.0, 13.0] + [14.0] * 8)                      # eight above the frozen CL at the end of the series
    full = signal_records(np.arange(12), t, x, [lim], rules.CUSTOM, custom_rules=R4)
    shown = x[4:]                                                          # a display window that starts later has a different mean
    assert abs(np.mean(shown) - CL) > 0.4
    assert [r["point_id"] for r in full] == [11]
    win = signal_records(np.arange(4, 12), t[4:].reset_index(drop=True), shown, [lim], rules.CUSTOM, custom_rules=R4)
    assert [r["point_id"] for r in win] == [11]                            # the frozen CL gives the same decision


def test_178_3():
    assert _ev([13.0, 12.0, 13.0, 12.0, 11.0, 12.0, 13.0, 12.0]) == [(7, "LOWER")]
    assert _ev([14, 15, 14, 16, 15, 14, 17, 14]) == [(i, "LOWER" if s == "UPPER" else "UPPER") for i, s in _ev([2 * CL - v for v in [14, 15, 14, 16, 15, 14, 17, 14]])]


def test_178_4():
    z = np.random.default_rng(1784).standard_normal(2_000_000)
    n = len(z)
    side = np.sign(z)
    windows = np.ones(n - 7, bool)
    for k in range(8):
        windows &= side[k:n - 7 + k] > 0
    w2 = np.ones(n - 7, bool)
    for k in range(8):
        w2 &= side[k:n - 7 + k] < 0
    rate = np.mean(windows | w2)
    assert abs(rate - 2 * 0.5 ** 8) / (2 * 0.5 ** 8) < 0.10


def test_178_5():
    x = [13.5] * 4 + [14, 14, 13.5, 13.5, 14, 13.5, 13.5, 14, 14, 14]
    r = rules.on_centre_share(x, CL)
    assert r["n_on_centre"] == 8 and abs(r["share"] - 8 / 14) <= 1e-12 and r["coarse_resolution"] is True
    assert rules.on_centre_share([14.0, 15.0, 13.0, 13.4], CL)["coarse_resolution"] is False
