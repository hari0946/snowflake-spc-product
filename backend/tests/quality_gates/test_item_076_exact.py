"""Quality gates for item [76] Exact (probability) limits."""
import math

from scipy.stats import binom, poisson

from app.spc.charts_attribute import exact_probability_limits as exact


def test_76_1():
    b = binom(100, 0.05)
    assert abs(b.cdf(11) - 0.99573) <= 1e-5 and abs(b.cdf(12) - 0.99854) <= 1e-5 and abs(b.cdf(13) - 0.99954) <= 1e-5
    r = exact("binomial", 5.0, n=100)
    assert r.ucl == 13 and abs(r.achieved_alpha_upper - 0.00046) <= 1e-5
    assert abs(r.three_sigma_ucl - 11.5383) <= 1e-4 and abs(b.sf(11) - 0.0043) <= 1e-3
    assert abs(r.p_zero - 0.00592) <= 1e-5 and r.lcl is None
    p = exact("poisson", 4.0)
    assert p.ucl == 11 and abs(poisson(4).cdf(10) - 0.99716) <= 1e-5


def test_76_2():
    assert exact("binomial", 5.0, n=100).ucl == int(binom.ppf(0.99865, 100, 0.05))
    assert exact("poisson", 4.0).ucl == int(poisson.ppf(0.99865, 4))
    for d, ucl in ((binom(100, 0.05), exact("binomial", 5.0, n=100).ucl), (poisson(4), exact("poisson", 4.0).ucl)):
        assert d.cdf(ucl) >= 1 - 0.00135 and d.cdf(ucl - 1) < 1 - 0.00135      # the smallest c that meets the condition


def test_76_3():
    r = exact("binomial", 5.0, n=100)
    b = binom(100, 0.05)
    assert b.cdf(r.ucl) >= 0.99865 > b.cdf(r.ucl - 1)


def test_76_4():
    for dist, mean, n in (("binomial", 5.0, 100), ("poisson", 4.0, None), ("binomial", 50.0, 1000)):
        r = exact(dist, mean, n=n)
        assert r.achieved_alpha_upper < 0.00135
        if r.achieved_alpha_lower is not None:
            assert r.achieved_alpha_lower <= 0.00135


def test_76_5():
    r = exact("binomial", 50_000.0, n=1_000_000)
    ref = binom.ppf(0.99865, 1_000_000, 0.05)
    assert r.ucl == int(ref)
    assert abs(r.ucl - (50_000 + 3 * math.sqrt(1_000_000 * 0.05 * 0.95))) < 100          # close to the normal approximation
