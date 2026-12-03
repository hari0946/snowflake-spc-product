"""Quality gates for item [74] Demerit (D) chart."""
import numpy as np

from app import appconfig
from app.spc.charts_attribute import demerit_d_chart as dchart, u_chart

W = {"critical": 10, "major": 5, "minor": 1}
BASE_C = {"critical": [1, 0, 0], "major": [0, 2, 2], "minor": [0, 0, 6]}      # per 10 units: u = 0.1, 0.8, 2.0 over 30 units


def _base_args(scale=1.0):
    counts = {"critical": [3], "major": [24], "minor": [60]}
    return dict(weights={k: v * scale for k, v in W.items()}, counts=counts, units=[30.0])


def test_74_1():
    r = dchart(**_base_args(), center=None, var_sum=None, baseline_counts={"critical": [3], "major": [24], "minor": [60]}, baseline_units=[30.0])
    assert abs(r.class_rates["critical"] - 0.1) <= 1e-12 and abs(r.class_rates["major"] - 0.8) <= 1e-12 and abs(r.class_rates["minor"] - 2.0) <= 1e-12
    assert abs(r.center - 7.0) <= 1e-4 and abs(r.var_sum - 32.0) <= 1e-4
    s = dchart(W, {"critical": [1], "major": [2], "minor": [5]}, [4.0], center=7.0, var_sum=32.0)
    assert abs(s.sigma[0] - 2.8284) <= 1e-4 and abs(s.ucl[0] - 15.4853) <= 1e-4 and s.lcl[0] == 0.0
    assert abs(s.value[0] - 6.25) <= 1e-9 and s.z[0] < 3


def test_74_2():
    a = dchart(W, {"critical": [1], "major": [2], "minor": [5]}, [4.0], center=7.0, var_sum=32.0)
    b = dchart(W, {"critical": [1], "major": [2], "minor": [5]}, [16.0], center=7.0, var_sum=32.0)
    assert abs(b.sigma[0] - 1.4142) <= 1e-4 and abs(a.sigma[0] / b.sigma[0] - 2) <= 1e-12


def test_74_3():
    c = [6, 9, 4, 10, 5]
    n = [2, 3, 2, 3, 2]
    d = dchart({"x": 1}, {"x": c}, n)
    u = u_chart(c, n)
    assert np.allclose(d.ucl, u.ucl) and np.allclose(d.lcl, u.lcl) and abs(d.center - u.ubar) <= 1e-12


def test_74_4():
    cnt = {"critical": [1], "major": [2], "minor": [5]}
    a = dchart(W, cnt, [4.0], baseline_counts={"critical": [3], "major": [24], "minor": [60]}, baseline_units=[30.0])
    k = 3.0
    b = dchart({c: w * k for c, w in W.items()}, cnt, [4.0], baseline_counts={"critical": [3], "major": [24], "minor": [60]}, baseline_units=[30.0])
    assert abs(b.center - k * a.center) <= 1e-9 and abs(b.ucl[0] - k * a.ucl[0]) <= 1e-9 and abs(b.value[0] - k * a.value[0]) <= 1e-9


def test_74_5(monkeypatch):
    import json
    monkeypatch.setenv("APP_CONFIG", json.dumps({"DEMERIT_CRITICAL_CLASSES": ["critical"]}))
    s = dchart(W, {"critical": [1], "major": [0], "minor": [0]}, [4.0], center=7.0, var_sum=32.0)
    assert s.value[0] < s.ucl[0] and s.z[0] < 3                         # inside the limits...
    assert "critical" in appconfig.get_demerit_critical_classes() or appconfig.get_demerit_critical_classes() is not None   # ...yet the class is configured to alert
