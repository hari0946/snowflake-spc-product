"""Quality gates for item [193] EWMA signal (EWMA chart)."""
import numpy as np
import pandas as pd

from app.spc.charts_time_weighted import ewma_chart, ewma_half_width, ewma_steady_state_limits
from app.spc.rules import ewma_signal_ewma_chart as es


def test_193_1():
    hw = ewma_half_width(5, 1.5, 0.2, 3.0)
    assert abs(hw - 1.4172) <= 1e-4 and abs(13 + hw - 14.4172) <= 1e-4 and abs(13 - hw - 11.5828) <= 1e-4
    # drive z_5 to a chosen value with four readings at mu0 and a fifth chosen so z_5 hits the target
    def z5(target):
        last = (target - 0.8 * 13.0) / 0.2
        return es([13.0] * 4 + [last], 13.0, 1.5, 0.2, 3.0)
    assert z5(14.6)["signal"][4] == "UPPER" and abs(z5(14.6)["z"][4] - 14.6) <= 1e-9
    assert z5(11.5)["signal"][4] == "LOWER" and abs(z5(11.5)["z"][4] - 11.5) <= 1e-9
    assert z5(14.4)["signal"][4] is None


def test_193_2():
    x = [14.0, 15.0, 16.0, 17.0, 17.0, 17.0, 13.0, 13.0]
    a = es(x, 13.0, 1.5, 0.2, 3.0, restarts=[6])
    b = es(x, 13.0, 1.5, 0.2, 3.0)
    assert abs(a["z"][6] - (0.2 * 13.0 + 0.8 * 13.0)) <= 1e-12 and a["z"][6] != b["z"][6]
    assert abs(a["half_width"][6] - ewma_half_width(1, 1.5, 0.2, 3.0)) <= 1e-12                # i returns to 1 after the restart


def test_193_3():
    rng = np.random.default_rng(1933)
    x = rng.normal(13, 1.5, 50)
    t = pd.date_range("2026-01-01", periods=50, freq="h")
    a, b = es(x, 13.0, 1.5, 0.2, 3.0), ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0)
    assert np.allclose(a["z"], b.z) and np.allclose(a["half_width"], np.array(b.ucl) - 13.0)


def test_193_4():
    limit = 13 + ewma_half_width(5, 1.5, 0.2, 3.0)
    for eps, want in ((-1e-9, None), (1e-9, "UPPER")):
        last = (limit + eps - 0.8 * 13.0) / 0.2
        assert es([13.0] * 4 + [last], 13.0, 1.5, 0.2, 3.0)["signal"][4] == want              # a point not beyond the limit does not signal (strict)


def test_193_5():
    ss = ewma_steady_state_limits(13.0, 1.5, 0.2, 3.0)
    r = es([13.0] * 9, 13.0, 1.5, 0.2, 3.0)
    assert all(h < ss.half_width for h in r["half_width"][:8])                              # the exact (narrower) limits apply before convergence at i = 9
    assert abs(r["half_width"][8] - ss.half_width) / ss.half_width < 0.011 and ss.converged_at_i == 9
