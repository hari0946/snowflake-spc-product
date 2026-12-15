# Say that this file tests guardrail item 62, the V-mask CUSUM.
"""Guardrails item 62: V-mask CUSUM. One test per guardrail: test_g62_<n>."""
# Import subprocess to run a separate Python program.
import subprocess
# Import sys to find the Python program.
import sys
# Import time to measure how long the work takes.
import time

# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the tabular CUSUM and the V-mask CUSUM functions.
from app.spc.charts_time_weighted import tabular_cusum, v_mask_cusum
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the frozen series helper from the CUSUM tests.
from tests.test_cusum import chart, frozen_series

# Make 30 times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=30, freq="min")


# Start the test for guardrail 62.1, which checks that signals do not need a plotting library.
def test_g62_1():
    # Write a small program that imports the chart code.
    code = ("import sys; import app.spc.charts_time_weighted as m, app.services.charts; "
            # Continue the program so it prints any plotting modules that were loaded.
            "bad = [n for n in sys.modules if n.split('.')[0] in ('matplotlib', 'PIL', 'plotly', 'bokeh', 'cairo', 'pygame')]; print(bad)")
    # Run that program in a separate process.
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".")
    # Check that no plotting module was loaded.
    assert out.stdout.strip() == "[]", out.stdout + out.stderr                           # signals never depend on a plotting module
    # Make readings with a shift.
    x = [13.0] * 5 + [16.0] * 6
    # Build the V-mask chart.
    r = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    # Build the tabular chart.
    tab = tabular_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    # Check that both give the same signals and totals, because it is arithmetic and not geometry.
    assert r.signal == tab.signal and r.c_plus == tab.c_plus                              # the same numbers as the tabular form: arithmetic, not geometry


# Start the test for guardrail 62.2, which covers bad design values.
def test_g62_2(monkeypatch):
    # Loop over five bad pairs of k and h.
    for k, h in ((0.0, 5.0), (-0.5, 5.0), (0.5, 0.0), (0.5, -1.0), (float("nan"), 5.0)):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to build the chart with that pair.
            v_mask_cusum([13.0], T[:1], 13.0, 1.0, k, h)
        # Check that the error is a 400.
        assert getattr(e.value, "status_code", None) == 400
    # Build a chart with k set to zero.
    row_chart = chart(CUSUM_K=0.0)
    # Import the frozen limit row helper.
    from tests.test_charts_api import frozen_row
    # Build a frozen limit row that uses the CUSUM method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5) | {"SIGMA_METHOD": "cusum_mr"}
    # Set up the fake database with the readings, the bad chart and the limit.
    FakeRepo(monkeypatch, values=[13.0] * 6, chart=row_chart, limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Check that asking for the V-mask view is refused with a 400 error.
        assert c.get("/api/v1/charts/10/series", params={**Q, "view": "vmask"}).status_code == 400


# Start the test for guardrail 62.3, which covers a sigma of zero.
def test_g62_3():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with a sigma of zero.
        v_mask_cusum([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0)


# Start the test for guardrail 62.4, which covers an explicit reset.
def test_g62_4():
    # Make readings with a shift and a return to target.
    x = [13.0] * 3 + [20.0] * 4 + [13.0] * 4
    # Build the V-mask chart.
    r = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    # Find the first point that signals.
    first = next(i for i, s in enumerate(r.signal) if s)
    # Build the chart again with an explicit reset after the first signal.
    reset = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0, reset_times=[T[first] + pd.Timedelta(seconds=30)])
    # Remember the position after the signal.
    j = first + 1
    # Check that the sum restarts after the reset.
    assert reset.restarted[j] is True and reset.i[j] == 1 and reset.s[j] == pytest.approx(x[j] - 13.0)       # S restarts at 0 (plus the first deviation)
    # Check that without a recorded reset the chart never restarts by itself.
    assert not any(r.restarted)                                                           # without a recorded reset it never restarts by itself


# Start the test for guardrail 62.5, which covers large data and speed.
def test_g62_5():
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(1)
    # Set the number of readings to 200,000.
    n = 200_000
    # Make 200,000 random readings.
    x = rng.normal(13.0, 1.0, n)
    # Make 200,000 times, one second apart.
    t = pd.date_range("2026-01-01", periods=n, freq="s")
    # Note the start time.
    t0 = time.perf_counter()
    # Build the V-mask chart.
    r = v_mask_cusum(x, t, 13.0, 1.0, 0.5, 5.0)
    # Check that it took under 60 seconds and has one value per reading.
    assert time.perf_counter() - t0 < 60 and len(r.s) == n                                # O(n) through the tabular recursion


# Start the test for guardrail 62.6, which covers bad numbers in the data.
def test_g62_6(monkeypatch):
    # Get the frozen series for readings that include not-a-number and infinite values.
    resp = frozen_series(monkeypatch, [13.0, 14.5, float("nan"), 14.0, float("inf"), 13.5])
    # Read the response.
    d = resp.json()
    # Check that two bad readings were counted and every point has a real value.
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Try to build the V-mask chart with a not-a-number value.
        v_mask_cusum([13.0, float("nan")], T[:2], 13.0, 1.0, 0.5, 5.0)
