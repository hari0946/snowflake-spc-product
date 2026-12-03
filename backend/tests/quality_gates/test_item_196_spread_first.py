"""Quality gates for item [196] Logic: Check the spread chart first."""
import numpy as np

from app.spc.logic import centre_signals, check_the_spread_chart_first as gate
from app.spc.multivariate import check_generalized_variance_first as gv_gate
from app.spc.subgroups import d3_and_d4
from tests.fixtures import SAMPLE_B
from tests.test_xbar_r import frozen_series


def test_196_1(monkeypatch):
    new = [10, 20, 12, 18, 21]
    assert np.ptp(new) == 11 and abs(np.mean(new) - 16.2) <= 1e-12 and 11 > 4 * d3_and_d4(5)[1] > 8.4579 and 16.2 > 15.8073
    d = frozen_series(monkeypatch, list(SAMPLE_B) + new)
    assert d["spread_chart_in_control"] is False and d["interpretation_blocked"] is True
    assert d["out_of_control_subgroup_ids"] == [5]                          # the R panel shows the signal
    assert all(p["signals"] == [] for p in d["points"])                     # the X-bar panel carries none


def test_196_2():
    held = [{"rule_code": "beyond_limit"}]
    blocked = gate(1)
    assert centre_signals(blocked["interpretation_blocked"], held) == []
    opened = gate(0)                                                        # the spread signal is excluded with a recorded cause: it is no longer counted
    assert opened["interpretation_blocked"] is False and centre_signals(opened["interpretation_blocked"], held) == held


def test_196_3():
    from app.spc.charts import CHART_TYPES
    assert CHART_TYPES["XBAR_R"].spread_gate == "range" and CHART_TYPES["XBAR_S"].spread_gate == "s"
    assert gate(2)["interpretation_blocked"] is True                       # X-bar / R and X-bar / S share this gate
    from app.services.logic import spread_signals_in
    assert spread_signals_in is not None                                   # I / MR is covered in gate 5
    g = gv_gate(False, [{"point": 3}])
    assert g["interpretation_blocked"] is True and g["t2_signals"] == [] and gv_gate(True, [{"point": 3}])["t2_signals"] == [{"point": 3}]


def test_196_4(monkeypatch):
    from app.spc import constants
    d3, d4, clamped = d3_and_d4(5)
    assert d3 == 0.0 and clamped is True
    d = frozen_series(monkeypatch, list(SAMPLE_B) + [11, 11, 11, 11, 11])   # R = 0: below a clamped LCL, not a signal
    assert d["spread_chart_in_control"] is True and d["interpretation_blocked"] is False


def test_196_5():
    import pandas as pd
    from app.services.logic import spread_signals_in
    from app.spc.charts import CHART_TYPES
    from app.spc.charts import imr_plot_points
    from tests.fakes import measurements_frame
    smooth = imr_plot_points(measurements_frame([10, 11, 10.5, 11, 10, 10.5, 11, 10.5, 10, 11]))
    jump = imr_plot_points(measurements_frame([10, 11, 10.5, 11, 10, 10.5, 11, 10.5, 10, 30]))
    ctype = CHART_TYPES["I_MR"]
    assert spread_signals_in(smooth, ctype) == 0 and spread_signals_in(jump, ctype) >= 1
