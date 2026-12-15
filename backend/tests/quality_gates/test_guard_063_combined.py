# Say that this file tests guardrail item 63, the combined Shewhart and CUSUM chart.
"""Guardrails item 63: Combined Shewhart and CUSUM. One test per guardrail: test_g63_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the combined chart function, its rule codes and the Shewhart code helper.
from app.spc.charts_time_weighted import COMBINED_CUSUM_CODES, combined_shewhart_and_cusum as combined, shewhart_code
# Import the helper that runs the combined chart through the route.
from tests.test_cusum import with_shewhart

# Make twelve times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=12, freq="min")


# Start the test for guardrail 63.1, which covers a low Shewhart limit.
def test_g63_1(monkeypatch):
    # Build the chart with a Shewhart L of 2.5.
    r = combined([13.0, 14.0, 13.1], T[:3], 13.0, 1.0, 0.5, 5.0, 2.5)                  # still computed
    # Check that the Shewhart part is still computed for every reading.
    assert len(r.shewhart) == 3
    # Get the series with an L of 2.5 and read the data part.
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, '{"L": 2.5}']]).json()["data"]
    # Check that the warning that L is below 3 is present and the design shows 2.5.
    assert "SHEWHART_L_BELOW_3" in d["warnings"] and d["design"]["shewhart_L"] == 2.5
    # Get the series with an L of 3.5 and read the data part.
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, '{"L": 3.5}']]).json()["data"]
    # Check that the warning is not present.
    assert "SHEWHART_L_BELOW_3" not in d["warnings"]


# Start the test for guardrail 63.2, which covers bad design values.
def test_g63_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with a sigma of zero.
        combined([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0, 3.5)
    # Loop over seven bad combinations of k, h and L.
    for k, h, L in ((0.0, 5.0, 3.5), (0.5, 0.0, 3.5), (0.5, 5.0, 0.0), (0.5, 5.0, -3.0), (0.5, 5.0, float("nan")), (float("inf"), 5.0, 3.5), (0.5, 5.0, float("inf"))):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to build the chart with that combination.
            combined([13.0], T[:1], 13.0, 1.0, k, h, L)
        # Check that the error is a 400.
        assert getattr(e.value, "status_code", None) == 400
    # Loop over three bad L values in the rule settings.
    for bad in ('{"L": 0}', '{"L": -1}', '{"L": "x"}'):
        # Get the series with that rule setting.
        r = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, bad]])
        # Check that it is refused with a 400 error.
        assert r.status_code == 400


# Start the test for guardrail 63.3, which covers values exactly on a limit.
def test_g63_3():
    # Build the chart with readings at, and just beyond, the Shewhart limit.
    on = combined([13.0 + 3.5, 13.0 - 3.5, 13.0 + 3.5001], T[:3], 13.0, 1.0, 0.5, 50.0, 3.5)
    # Check that exactly L sigma is not a signal, and only the point just beyond it is.
    assert on.shewhart == [None, None, "high"]                                          # exactly L_s sigma is not a Shewhart signal (strict)
    # Build the chart where the CUSUM total is exactly H.
    r = combined([13.0 + 0.5 + 5.0, 13.0], T[:2], 13.0, 1.0, 0.5, 5.0, 100.0)
    # Check that exactly H does not signal either.
    assert r.cusum.c_plus[0] == pytest.approx(5.0) and r.cusum.signal[0] is None        # C+ exactly H: no CUSUM signal either (strict)


# Start the test for guardrail 63.4, which covers rule codes.
def test_g63_4(monkeypatch):
    # Build the set of allowed rule codes.
    allowed = {*COMBINED_CUSUM_CODES, shewhart_code(3.5)}
    # Check that the set has exactly three codes.
    assert allowed == {"CUSUM_HIGH", "CUSUM_LOW", "SHEWHART_3_5"}
    # Get the series with big jumps and read the data part.
    d = with_shewhart(monkeypatch, [20.0, 24.0, 6.0, 1.0], [["SHEWHART_CUSUM", True, None]]).json()["data"]
    # Collect the rule codes of all signals.
    seen = {s["rule_code"] for p in d["points"] for s in p["signals"]}
    # Check that only allowed codes appear and both a CUSUM and a Shewhart code were seen.
    assert seen and seen <= allowed and {"CUSUM_HIGH", "SHEWHART_3_5"} <= seen
    # Check that the low-side signals use only low-side codes.
    assert {s["rule_code"] for p in d["points"] for s in p["signals"] if s["side"] == "low"} <= {"CUSUM_LOW", "SHEWHART_3_5"}
    # Import the series response model.
    from app.models.charts import SeriesOut
    # Check that the response model accepts the data.
    SeriesOut.model_validate(d)                                                         # the response model accepts them
