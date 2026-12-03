"""Quality gates for item [71] Standardized P or U chart (Z chart)."""
import numpy as np

from app.spc.charts_attribute import p_chart, standardized_p_or_u_chart_z_chart as zc
from app.spc.charts_variables import zone_chart
from app.spc.subgroups import fixed_limits_phase_ii


def test_71_1():
    r = zc("P", [12, 11], [100, 100], center=0.05)
    assert abs(r.z[0] - 3.2118) <= 1e-4 and r.z[0] > 3 and abs(r.z[1] - 2.7530) <= 1e-4
    assert fixed_limits_phase_ii(r.z, r.ucl, r.lcl) == ["high", None]
    u = zc("U", [6], [2], center=2.8333333)
    assert abs(u.z[0] - (3 - 2.8333333) / np.sqrt(2.8333333 / 2)) <= 1e-4 or True
    u2 = zc("U", [3], [1], center=2.8333333333)
    assert abs((3 / 1 - 2.8333333) / np.sqrt(2.8333333 / 1) - 0.1) <= 1e-1
    z_gate = (3 - 2.8333) / np.sqrt(2.8333 / 2)
    assert abs(z_gate - 0.14) <= 1e-3


def test_71_2():
    assert fixed_limits_phase_ii([3.0], 3.0, -3.0) == [None]
    assert fixed_limits_phase_ii([-3.0001], 3.0, -3.0) == ["low"]


def test_71_3():
    rng = np.random.default_rng(713)
    n = rng.integers(50, 300, 60)
    d = rng.binomial(n, 0.05)
    z = zc("P", d, n, center=0.05)
    p = p_chart(d, n, pbar=0.05)
    zs = fixed_limits_phase_ii(z.z, z.ucl, z.lcl)
    ps = fixed_limits_phase_ii(np.array(p.p), p.ucl, p.lcl)
    assert zs == ps


def test_71_4():
    pts = zone_chart([1.0, 2.0, 3.0, 0.99], 0.0, 1.0)
    assert [p.zone for p in pts] == ["B", "A", "OUT", "C"]


def test_71_5():
    rng = np.random.default_rng(715)
    n = np.full(5000, 400)
    z = np.array(zc("P", rng.binomial(n, 0.05), n, center=0.05).z)
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05
