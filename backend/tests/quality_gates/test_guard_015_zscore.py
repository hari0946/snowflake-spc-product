# Say that this file tests guardrail item 15, the z-score, one test per guardrail.
"""Guardrails item 15: Z-score. One test per guardrail: test_g15_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import copy to make full copies of data.
import copy
# Import pathlib to work with file paths.
import pathlib

# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the z-score code can raise.
from app.errors import InsufficientData, InvalidInput
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the window values and the limit row helper from the other z-score test file.
from tests.test_zscore import W, limit_row

# Store the address of the z-scores route for parameter 1.
URL = "/api/v1/parameters/1/zscores"
# Work out the path of the app folder from this file's location.
APP = pathlib.Path(__file__).resolve().parents[2] / "app"


# Define a helper that calls the route with a chart and saved limits.
def _get(monkeypatch, values, params, limits=None):
    # Set up the fake database with the readings, a chart and the limits.
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(), limits=limits)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return both the response and the fake database.
        return c.get(URL, params={**W, **params}), fake


# Start the test for guardrail 15.1, which covers a sigma of zero.
def test_g15_1(monkeypatch):
    # Call the baseline mode with a limit whose sigma is zero.
    r, _ = _get(monkeypatch, [5.0, 6.0], {"mode": "baseline", "chart_id": 10}, [limit_row(1, "2026-01-01", sigma=0.0)])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the reason is zero variance and no point has a z-score.
    assert r.status_code == 200 and d["reason_code"] == "ZERO_VARIANCE" and all(p["z"] is None for p in d["points"])
    # Check that the response text contains no Infinity or NaN.
    assert "Infinity" not in r.text and "NaN" not in r.text
    # Call the descriptive mode with equal readings.
    r, _ = _get(monkeypatch, [4.0, 4.0, 4.0], {"mode": "descriptive"})
    # Check that it also gives the zero variance reason and no z-scores.
    assert r.json()["data"]["reason_code"] == "ZERO_VARIANCE" and all(p["z"] is None for p in r.json()["data"]["points"])


# Start the test for guardrail 15.2, which covers bad modes and missing limits.
def test_g15_2(monkeypatch):
    # Loop over three invalid mode names.
    for bad in ("other", "", "Baseline"):
        # Call the route with that mode.
        r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": bad})
        # Check that it is a 400 invalid-input error, and show the mode if not.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    # Call the baseline mode when no limits exist.
    r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": "baseline", "chart_id": 10}, [])
    # Check that it is a 404 error saying limits were not found.
    assert r.status_code == 404 and r.json()["code"] == "LIMITS_NOT_FOUND"


# Start the test for guardrail 15.3, which covers the hint and the rule engine.
def test_g15_3(monkeypatch):
    # Call the descriptive mode.
    r, _ = _get(monkeypatch, [1.0, 2.0, 4.0], {"mode": "descriptive"})
    # Check that the hint says it is not valid for outlier testing.
    assert r.json()["data"]["hint"] == "not valid for outlier testing"
    # Call the baseline mode with saved limits.
    r, _ = _get(monkeypatch, [1.0, 2.0], {"mode": "baseline", "chart_id": 10}, [limit_row(1, "2026-01-01")])
    # Check that there is no hint.
    assert r.json()["data"]["hint"] is None
    # rule engines cannot call the descriptive reference: nothing in rules / signals code imports it
    # Name the two functions that rule code must never import.
    names = {"descriptive_reference", "z_score"}
    # Loop over four rule and signal files.
    for rel in ("spc/rules.py", "services/rules.py", "services/signals.py", "api/rules.py"):
        # Build the full path of that file.
        path = APP / rel
        # Check whether the file does not exist.
        if not path.exists():
            # If so, skip it.
            continue
        # Start an empty set of names used in the file.
        used = set()
        # Walk through every part of the code tree of the file.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            # Check whether this part is an import name.
            if isinstance(node, ast.alias):
                # If so, remember the last part of the name.
                used.add(node.name.split(".")[-1])
            # Otherwise check whether it is an attribute such as a dot name.
            elif isinstance(node, ast.Attribute):
                # If so, remember the attribute name.
                used.add(node.attr)
            # Otherwise check whether it is a plain name.
            elif isinstance(node, ast.Name):
                # If so, remember the name.
                used.add(node.id)
        # Check that none of the forbidden names are used in this file.
        assert not (used & names), (rel, used & names)
    # Check that the main rules file really exists.
    assert (APP / "spc" / "rules.py").exists()


# Start the test for guardrail 15.4, which covers bad input to the pure function.
def test_g15_4():
    # Loop over four bad values, including text, none, not-a-number and infinity.
    for bad in ("abc", None, float("nan"), float("inf")):
        # Expect an invalid-input or value error in the next block.
        with pytest.raises((InvalidInput, ValueError)) as e:
            # Call the z-score function with the bad value.
            basic_stats.z_score(bad, 10.0, 2.0)
        # Check whether the bad value was text or none.
        if bad in ("abc", None):
            # If so, check that the error is an invalid-input error with status 400.
            assert isinstance(e.value, InvalidInput) and e.value.status_code == 400
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Call the function with a list that contains text.
        basic_stats.z_score([1.0, "x"], 10.0, 2.0)
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Call the descriptive reference with a single reading.
        basic_stats.descriptive_reference([5.0])
    # Check that one reading was found and two are needed.
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    # Run a harmless expression that does nothing, kept from the original test.
    r, _ = _get(monkeypatch=None, values=None, params=None) if False else (None, None)


# Start the test for guardrail 15.5, which checks that frozen limits are never changed.
def test_g15_5(monkeypatch):
    # Create one saved limit row.
    rows = [limit_row(1, "2026-01-01")]
    # Make a full copy of it to compare with later.
    before = copy.deepcopy(rows)
    # Call the baseline mode with those limits.
    r, fake = _get(monkeypatch, [12.0, 15.0], {"mode": "baseline", "chart_id": 10}, rows)
    # Check that the request succeeded.
    assert r.status_code == 200
    # Check that the stored limits are unchanged and nothing new was saved.
    assert fake.limits == before and fake.inserted_limits == []                      # the frozen row is read, never rewritten
    # Check that the mean in the response is 13.5.
    assert r.json()["data"]["mean"] == 13.5
