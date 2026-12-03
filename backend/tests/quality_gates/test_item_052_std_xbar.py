"""Quality gates for item [52] Standardized X-bar chart."""
import numpy as np

from app.spc.basic_stats import sample_standard_deviation as sd
from app.spc.charts_variables import standardized_x_bar_chart, standardized_z, zone_chart
from app.spc.subgroups import fixed_limits_phase_ii

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_52_1():
    assert abs(standardized_z([14], [5], 13.5, 1.5811)[0] - 0.7071) <= 1e-4
    assert abs(standardized_z([14], [5], 13.5, 1.6060)[0] - 0.6962) <= 1e-4
    assert standardized_z([13.5], [5], 13.5, 1.5811) == [0.0]
    assert fixed_limits_phase_ii([3.0], 3.0, -3.0) == [None]


def test_52_2():
    a = standardized_z([14.0], [4], 13.5, 1.5811)[0]
    b = standardized_z([14.0], [9], 13.5, 1.5811)[0]
    assert b > a and abs(a - 0.5 / (1.5811 / 2)) <= 1e-12


def test_52_3():
    xb = [float(np.mean(g)) for g in SG]
    s = [float(np.std(g, ddof=1)) for g in SG]
    r = standardized_x_bar_chart(xb, s, [5] * 4)
    flat = [v for g in SG for v in g]
    assert abs(r.sigma_within - 1.6060) <= 1e-3 and abs(r.sigma_within - sd(flat)) > 0.1       # not the overall s (1.8496)
    assert abs(r.z[0] - (13.0 - 13.5) / (1.6060 / np.sqrt(5))) <= 1e-3


def test_52_4():
    pts = zone_chart([0.0, 1.0, 2.0, 3.0], 0.0, 1.0)
    assert [p.zone for p in pts] == ["C", "B", "A", "OUT"]                  # exactly 1, 2, 3 go to the outer zone


def test_52_5():
    rng = np.random.default_rng(525)
    g = rng.normal(10, 2, (400, 5))
    r = standardized_x_bar_chart(g.mean(1), g.std(1, ddof=1), [5] * 400)
    z = np.array(r.z)
    assert abs(z.mean()) < 0.1 and abs(z.std() - 1) < 0.1
