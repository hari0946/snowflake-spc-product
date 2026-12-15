# Say that this file tests guardrail item 51, the short-run Z-MR chart.
"""Guardrails item 51: Short-run chart (Z-MR). One test per guardrail: test_g51_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the precondition error type.
from app.errors import PreconditionFailed
# Import the product estimate type and the Z-MR chart functions.
from app.spc.charts_variables import ProductEstimate, product_estimates, short_run_chart_z_mr as zmr
# Import the sample data and helpers from the Z-MR tests.
from tests.test_zmr_chart import FROZEN, HIST, series, setup


# Start the test for guardrail 51.1, which covers a product with no baseline.
def test_g51_1(monkeypatch):
    # Set up the fake database with four readings from products A, B, A and C.
    setup(monkeypatch, [53.0, 76.0, 57.0, 30.0], ["A", "B", "A", "C"], HIST, [FROZEN])
    # Get the series and read the data part.
    d = series().json()["data"]
    # Take the fourth point, which is from product C.
    p = d["points"][3]
    # Check that it is not evaluated, has no z-score, has the no-baseline reason and has no signals.
    assert p["evaluated"] is False and p["z"] is None and p["z_reason_code"] == "NO_BASELINE" and p["signals"] == []      # hollow, not evaluated
    # Check that product C is listed as missing a baseline.
    assert d["products_missing_baseline"] == ["C"]


# Start the test for guardrail 51.2, which covers a product with zero spread.
def test_g51_2(monkeypatch):
    # Set up the fake database with a product whose sigma is zero.
    setup(monkeypatch, [10.0, 53.0], ["Z", "A"], {**HIST, "Z": {"target": 10, "sigma": 0}}, [FROZEN])
    # Get the points of the series.
    p = series().json()["data"]["points"]
    # Check that the first point has no z-score and the reason is zero variance.
    assert p[0]["z"] is None and p[0]["z_reason_code"] == "ZERO_VARIANCE"
    # Work out estimates for a product with only four readings and no history.
    est = product_estimates([50.0, 51.0, 49.0, 50.5], ["P"] * 4)                         # four readings, no history: excluded
    # Check that such a product cannot be evaluated and has no target.
    assert est["P"].evaluable is False and est["P"].target is None
    # Check that five readings are enough.
    assert product_estimates([50.0, 51.0, 49.0, 50.5, 50.2], ["P"] * 5)["P"].evaluable is True
    # Check that a product with history is evaluable even with one reading.
    assert product_estimates([50.0], ["P"], {"P": (50.0, 2.0)})["P"].evaluable is True    # history makes a short run usable


# Start the test for guardrail 51.3, which covers the limits.
def test_g51_3(monkeypatch):
    # Set up the fake database with readings and no frozen limit.
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], HIST, [])
    # Get the first limit from the series.
    lim = series().json()["data"]["limits"][0]
    # Check that the limits are the fixed plus and minus three.
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["sigma_method"] == "zmr_by_product"    # the default is the fixed +/-3
    # Set up the fake database with a frozen limit.
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], HIST, [FROZEN])
    # Get the first limit from the series.
    lim = series().json()["data"]["limits"][0]
    # Check that the limits are still plus and minus three and not a trial.
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["is_trial"] is False


# Start the test for guardrail 51.4, which covers readings without a product.
def test_g51_4(monkeypatch):
    # Build a product estimate for product A.
    est = {"A": ProductEstimate("A", 50.0, 2.0, 10, "by_product", True)}
    # Build the chart with a reading that has no product.
    r = zmr([53.0, 55.0, 51.0], ["A", None, "A"], est)
    # Check that the reading without a product has no z-score, is not evaluated and is counted.
    assert r.reason[1] == "NO_PRODUCT" and r.z[1] is None and r.evaluated == [True, False, True] and r.n_no_product == 1
    # Check that the rejected reading takes no part in the moving range.
    assert r.mr_z[2] == pytest.approx(abs(0.5 - 1.5))                                    # the rejected reading takes no part in the MR
    # Set up the fake database with the same readings.
    setup(monkeypatch, [53.0, 55.0, 51.0], ["A", None, "A"], HIST, [FROZEN])
    # Get the series and read the data part.
    d = series().json()["data"]
    # Check that one reading was rejected for having no product and its point has no z-score.
    assert d["n_rejected_no_product"] == 1 and d["points"][1]["z"] is None


# Start the test for guardrail 51.5, which covers a missing target.
def test_g51_5(monkeypatch):
    # Set up the fake database with a product whose target is missing.
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], {"A": {"target": None, "sigma": 2}}, [FROZEN])
    # Expect a precondition error in the next block.
    with pytest.raises(PreconditionFailed) as e:
        # Import the app settings module.
        from app import appconfig
        # Ask for the historical data.
        appconfig.get_zmr_historical()
    # Check that it is a 409 error saying the target is missing, and that it names product A.
    assert e.value.status_code == 409 and e.value.code == "TARGET_MISSING" and e.value.extra["product_id"] == "A"
