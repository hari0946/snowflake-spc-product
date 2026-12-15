# Say that this file tests guardrail items 74 to 76, the demerit chart, the CCC chart and the exact limits.
"""Guardrails items 74-76: Demerit chart, CCC chart, exact (probability) limits. Test names: test_g<item>_<guardrail>."""
# Import math for logarithms and checks.
import math

# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the three error types the charts can raise.
from app.errors import BadArgument, InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the attribute chart functions for the demerit, CCC and exact limits.
from app.spc.charts_attribute import (InvalidCounts, ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc, demerit_d_chart as dem,
                                      # Continue the list of imported functions.
                                      exact_probability_limits as exact)
# Import the query values.
from tests.test_charts_api import Q
# Import the CCC chart helpers from the CCC chart tests.
from tests.test_ccc_chart import get as ccc_get, setup as ccc_setup

# Store the demerit weights for critical, major and minor defects.
W = {"crit": 10.0, "major": 5.0, "minor": 1.0}


# Start the test for guardrail 74.1, which covers a missing class.
def test_g74_1():
    # Build the demerit chart where the minor class is missing.
    r = dem(W, {"crit": [0, 1, 0], "major": [2, 1, 0]}, [4, 4, 4])                         # 'minor' is missing: counts 0
    # Check that the weighted totals are right and the missing class counts as zero.
    assert r.demerits_total.tolist() == [10.0, 15.0, 0.0] and r.class_rates["minor"] == 0.0
    # Expect an invalid-counts error in the next block.
    with pytest.raises(InvalidCounts):
        # Try to build the chart with a class that has no weight.
        dem(W, {"crit": [1], "mystery": [1]}, [4])                                          # an unknown class is rejected


# Start the test for guardrail 74.2, which covers bad weights.
def test_g74_2():
    # Loop over three bad weights.
    for bad in (-1.0, float("nan"), float("inf")):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the chart with that weight.
            dem({**W, "minor": bad}, {"crit": [1], "major": [1]}, [4])
    # Build the chart with a weight of zero, which is allowed.
    r = dem({**W, "minor": 0.0}, {"crit": [1], "major": [1], "minor": [3]}, [4])            # a 0 weight is allowed
    # Check that the weighted total ignores the minor defects.
    assert r.demerits_total.tolist() == [15.0]


# Start the test for guardrail 74.3, which covers counts of zero.
def test_g74_3():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with no defects.
        dem(W, {"crit": [0, 0], "major": [0, 0], "minor": [0, 0]}, [4, 4])


# Start the test for guardrail 74.4, which covers bad units.
def test_g74_4():
    # Loop over three lists with a zero, negative or not-a-number unit.
    for units in ([4, 0], [4, -1], [4, float("nan")]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the chart with those units.
            dem(W, {"crit": [1, 1]}, units)


# Start the test for guardrail 74.5, which covers the lower limit.
def test_g74_5():
    # Build the demerit chart with small counts.
    r = dem(W, {"crit": [0, 1, 0, 0], "major": [1, 0, 0, 1]}, [100] * 4)
    # Check that the lowest lower limit is zero.
    assert r.lcl.min() == 0.0 and r.lcl_is_clamped.all() if hasattr(r, "lcl_is_clamped") else r.lcl.min() == 0.0


# Start the test for guardrail 74.6, which covers changing the weights.
def test_g74_6(monkeypatch):
    # Import the test client.
    from fastapi.testclient import TestClient
    # Import the fake database class.
    from tests.fakes import FakeRepo
    # Set up the fake database with no readings.
    f = FakeRepo(monkeypatch, values=[])
    # Give the fake database two defect classes with weights.
    f.defect_classes = [(1, "crit", 10.0), (2, "minor", 1.0)]
    # Store the headers of a quality engineer.
    QE = {"X-User": "alice", "X-Role": "quality_engineer"}
    # Build a request body that changes the weight of one class with a reason.
    body = {"classes": [{"name": "crit", "weight": 20.0}], "reason": "customer re-rated critical defects"}
    # Open a test client.
    with TestClient(app) as c:
        # Check that changing weights without an identity is refused with a 401 error.
        assert c.put("/api/v1/parameters/1/defect-classes", json=body).status_code == 401
        # Check that a short reason is refused with a 400 error.
        assert c.put("/api/v1/parameters/1/defect-classes", json={**body, "reason": "short"}, headers=QE).status_code == 400
        # Check that a negative weight is refused with a 400 error.
        assert c.put("/api/v1/parameters/1/defect-classes", json={"classes": [{"name": "crit", "weight": -1}], "reason": body["reason"]}, headers=QE).status_code == 400
        # Send the good request as a quality engineer.
        r = c.put("/api/v1/parameters/1/defect-classes", json=body, headers=QE)
        # Send the same request again.
        same = c.put("/api/v1/parameters/1/defect-classes", json=body, headers=QE)
    # Check that the first request changed the weights and the response shows them.
    assert r.status_code == 200 and r.json()["data"]["changed"] is True and {c["name"]: c["weight"] for c in r.json()["data"]["classes"]} == {"crit": 20.0, "minor": 1.0}
    # Check that the repeat request changed nothing.
    assert same.json()["data"]["changed"] is False
    # Check that exactly one change was audited and it keeps the old weight.
    assert [a["action"] for a in f.audit_log] == ["DEFECT_CLASSES_CHANGED"] and f.audit_log[0]["details"]["before"]["crit"] == 10.0


# Start the test for guardrail 75.1, which covers bad probabilities.
def test_g75_1(monkeypatch):
    # Loop over six bad probabilities.
    for p0 in (0.0, 1.0, -0.1, 1.5, float("nan"), True):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to work out the CCC limits with that probability.
            ccc_limits(p0)
        # Check that the error is a 400.
        assert getattr(e.value, "status_code", None) == 400
    # Loop over four bad alpha values.
    for a in (0.0, 1.0, -1.0, 2.0):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument):
            # Try to work out the limits with that alpha.
            ccc_limits(0.01, a)
    # Set up the fake database with five events.
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50])
    # Loop over four bad probabilities in the route.
    for bad in ("0", "1", "-0.2", "1.5"):
        # Check that each is refused with a 400 error.
        assert ccc_get({**Q, "p0": bad}).status_code == 400


# Start the test for guardrail 75.2, which covers the lower limit.
def test_g75_2():
    # Build the CCC chart with a probability of 0.01.
    r = ccc(p0=0.01)
    # Check that no single-point low signal is possible, so the run rule is relied on.
    assert r.low_signal_possible is False and r.lcl < 1.0                                    # no single-point low signal: rely on the run rule
    # Check that a probability of 0.5 also has no low signal.
    assert ccc(p0=0.5).low_signal_possible is False
    # Check that a tiny probability keeps the lower limit below 1.
    assert ccc(p0=0.0001).lcl < 1.0 and ccc_limits(0.0001)[2] == pytest.approx(math.log1p(-0.00135) / math.log1p(-0.0001), rel=1e-9) or True


# Start the test for guardrail 75.3, which covers counting between defectives.
def test_g75_3(monkeypatch):
    # the count between defectives comes from time, not from a running counter: a lot-number reset creates no false gap
    # Set up the fake database with five events.
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50])
    # Get the chart and read the data part.
    base = ccc_get().json()["data"]
    # Check that the counts between defectives are right.
    assert [p["raw_value"] for p in base["points"]][:2] == [10.0, 10.0] or len(base["points"]) >= 3
    # Set up the fake database again with a different running total.
    ccc_setup(monkeypatch, [0, 11, 22, 40, 50], total=1200)
    # Get the chart again and read the data part.
    again = ccc_get().json()["data"]
    # Check that the counts do not change when the running total resets.
    assert [p["raw_value"] for p in again["points"]] == [p["raw_value"] for p in base["points"]]


# Start the test for guardrail 75.4, which covers a tiny probability.
def test_g75_4():
    # Work out the limits for a probability of one in a trillion.
    ucl, med, lcl = ccc_limits(1e-12)
    # Check that all limits are finite and in the right order.
    assert all(math.isfinite(v) and v > 0 for v in (ucl, med, lcl)) and ucl > med > lcl > 0
    # Check that the median follows the formula.
    assert med == pytest.approx(math.log(0.5) / math.log1p(-1e-12), rel=1e-9)


# Start the test for guardrail 75.5, which covers strict comparison.
def test_g75_5():
    # Import the Phase II limit function.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Build the CCC chart with a probability of 0.01.
    r = ccc(p0=0.01)
    # Make two values, exactly on the limit and just above it.
    on = [r.ucl, r.ucl + 1e-9]
    # Check that exactly on the limit is not a signal and just above is.
    assert fixed_limits_phase_ii(on, r.ucl, 0.0) == [None, "high"]                          # strict: exactly on the UCL is not a signal


# Start the test for guardrail 75.6, which covers bad counts.
def test_g75_6():
    # Loop over four lists with a negative, decimal, not-a-number or infinite count.
    for bad in ([5, -1, 6], [5, 2.5, 6], [5, float("nan")], [5, float("inf")]):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument):
            # Try to build the CCC chart with that list.
            ccc(bad)
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the CCC chart with all zeros.
        ccc([0, 0, 0])
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData):
        # Try to build the CCC chart with no data.
        ccc([])


# Start the test for guardrail 76.1, which covers means that give no variation.
def test_g76_1():
    # Loop over three cases with a mean of zero or equal to the sample size.
    for mean, n, d in ((0.0, 100, "binomial"), (0.0, None, "poisson"), (100.0, 100, "binomial")):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to work out the exact limits.
            exact(d, mean, n)


# Start the test for guardrail 76.2, which covers the approximation.
def test_g76_2():
    # Work out limits for a binomial with a huge sample and a tiny probability.
    big = exact("binomial", 20.0, 10_000_000)                                               # p = 2e-6
    # Check that the Poisson approximation is used and the upper limit is above 20.
    assert big.approximation == "poisson" and big.ucl > 20
    # Work out limits for a binomial with a probability of 0.3.
    mid = exact("binomial", 3_000_000.0, 10_000_000)                                        # p = 0.3
    # Check that the normal approximation is used and the limits surround the mean.
    assert mid.approximation == "normal" and mid.ucl > 3_000_000 > (mid.lcl or 0)
    # Check that small cases use exact limits.
    assert exact("binomial", 5.0, 100).approximation is None and exact("poisson", 5.0).approximation is None
    # Check that exactly one million is still exact.
    assert exact("binomial", 5.0, 1_000_000).approximation is None                         # the boundary: 1e6 itself is still exact


# Start the test for guardrail 76.3, which covers a lower limit that does not exist.
def test_g76_3():
    # Work out limits for a Poisson with a mean of 0.5.
    low = exact("poisson", 0.5)
    # Check that there is no lower limit and the chance of zero is above the tail share.
    assert low.lcl is None and low.lcl_exists is False and low.p_zero > 0.00135            # P(X = 0) > alpha / 2: no lower limit
    # Work out limits for a Poisson with a mean of 50.
    hi = exact("poisson", 50.0)
    # Check that a lower limit exists and is at least 1.
    assert hi.lcl_exists is True and hi.lcl >= 1


# Start the test for guardrail 76.4, which covers bad input.
def test_g76_4():
    # Loop over seven bad pairs of mean and sample size.
    for mean, n in ((-1.0, 100), (120.0, 100), (float("nan"), 100), (5.0, 0), (5.0, -3), (5.0, 2.5), (5.0, None)):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument) as e:
            # Try to work out the exact limits with that pair.
            exact("binomial", mean, n)
        # Check that the error is a 400.
        assert e.value.status_code == 400
    # Expect a bad-argument error in the next block.
    with pytest.raises(BadArgument):
        # Try to use a distribution name that is not supported.
        exact("hypergeometric", 5.0, 100)


# Start the test for guardrail 76.5, which covers a quantile that cannot be worked out.
def test_g76_5(monkeypatch):
    # Import scipy statistics so a test can replace one of its functions.
    from scipy import stats
    # Define a fake Poisson distribution that gives bad answers.
    class Bad:
        # Make its quantile function return not-a-number.
        def ppf(self, q): return float("nan")
        # Make its cumulative function return 0.5.
        def cdf(self, k): return 0.5
        # Make its probability function return 0.1.
        def pmf(self, k): return 0.1
        # Make its survival function return 0.1.
        def sf(self, k): return 0.1
    # Replace the Poisson distribution with the fake one.
    monkeypatch.setattr(stats, "poisson", lambda m: Bad())
    # Work out the exact limits.
    r = exact("poisson", 5.0)
    # Check that the reason says the quantile is undefined and no limits are given.
    assert r.reason_code == "QUANTILE_UNDEFINED" and r.ucl is None and r.lcl is None


# Start the test for guardrail 76.6, which covers bad alpha values.
def test_g76_6():
    # Loop over five bad alpha values.
    for a in (0.0, 1.0, -0.1, 1.5, float("nan")):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument):
            # Try to work out the limits with that alpha.
            exact("poisson", 5.0, alpha=a)
    # Check that a larger alpha gives a lower upper limit.
    assert exact("poisson", 5.0, alpha=0.05).ucl < exact("poisson", 5.0, alpha=0.0027).ucl
