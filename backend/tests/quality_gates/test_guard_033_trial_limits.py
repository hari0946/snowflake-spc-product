# Say that this file tests guardrail item 33, the trial limits of Phase I.
"""Guardrails item 33: Trial limits (Phase I). One test per guardrail: test_g33_<n>."""
# Import inspect to read the source code of functions.
import inspect

# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the repo module, which holds the database functions.
from app.db import repo
# Import the FastAPI app that is under test.
from app.main import app
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Store the address of the trial limits route for chart 10.
TRIAL = "/api/v1/charts/10/limits/trial"
# Store 25 well-behaved baseline readings.
BASE = [10.0, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.0, 10.2, 9.9, 10.1, 9.8, 10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.2, 10.0, 9.9, 10.1, 10.0, 9.8, 10.2]
# Define a helper that builds an individuals chart row.
def IMR(**kw):
    # Set the chart type and the baseline window.
    base = dict(CHART_TYPE="I_MR", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Define a helper that turns all the safety guards on.
def guards_on(monkeypatch):
    # Import json to build the APP_CONFIG setting as text.
    import json
    # Build the settings that switch every guard on, as in production.
    flags = {k: True for k in ("FREEZE_GUARDS", "EXCLUSION_GUARDS", "STREAM_GUARDS", "SPREAD_GATE")}     # production: every guard on
    # Set the app settings with those guards on.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **flags}))


# Start the test for guardrail 33.1, which checks that trial limits write nothing.
def test_g33_1(monkeypatch):
    # Set up the fake database with the baseline and one far-out reading.
    fake = FakeRepo(monkeypatch, values=BASE + [30.0], chart=IMR())                    # the last point is far out
    # Copy what the fake database holds now, to compare later.
    before = (list(fake.inserted_limits), list(fake.exclusion_calls), list(fake.audit_log), list(fake.corrections))
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the trial limits.
        r = c.post(TRIAL)
    # Check that the request succeeded.
    assert r.status_code == 200, r.text
    # Check that nothing was saved, excluded, logged or corrected.
    assert (fake.inserted_limits, fake.exclusion_calls, fake.audit_log, fake.corrections) == before       # nothing written, nothing excluded
    # Check that the exclusion count is not negative and nothing was excluded.
    assert r.json()["data"]["n_excluded"] >= 0 and fake.exclusion_calls == []
    # Read the source code of the trial limits function.
    src = inspect.getsource(__import__("app.services.subgroups", fromlist=["x"]).trial_limits_of_chart)
    # Check that this function does not call any save, insert or update function.
    assert "set_exclusion" not in src and "insert_" not in src and "update_" not in src


# Start the test for guardrail 33.2, which covers bad exclusion requests.
def test_g33_2(monkeypatch):
    # Set up the fake database with the baseline readings and the chart.
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR())
    # Store the address of the exclusion route for one reading.
    url = "/api/v1/measurements/1000/exclusion"
    # Open a test client.
    with TestClient(app) as c:
        # Build a list of bad requests, starting with a missing code and reason.
        bad = [{"is_excluded": True}, {"is_excluded": True, "code": "BAD_BATCH", "reason": ""}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "short"},
               # Continue with a reason that has a hidden control character and one with a line break.
               {"is_excluded": True, "code": "BAD_BATCH", "reason": "ten chars or more\x00 plus NUL"}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "line one\nline two ok ok"},
               # Finish with a reason that is too long and a code that is too long.
               {"is_excluded": True, "code": "BAD_BATCH", "reason": "y" * 501}, {"is_excluded": True, "code": "BAD_BATCH" * 60, "reason": "a long enough reason"}]
        # Loop over the bad requests.
        for body in bad:
            # Send that request.
            r = c.patch(url, json=body, headers=H)
            # Check that each is refused with a 400 error.
            assert r.status_code == 400, (body, r.status_code, r.text)
        # Check that nothing was excluded.
        assert fake.exclusion_calls == []
        # Make a text that looks like a database attack.
        inj = "'; DROP TABLE CTRL_EXCLUSION;--"
        # Send a good request that uses the attack text as the reason.
        r = c.patch(url, json={"is_excluded": True, "code": "TOOL_CHANGE", "reason": inj}, headers=H)
        # Check that it succeeded.
        assert r.status_code == 200, r.text
    # Check that the text was stored as plain text, exactly as typed.
    assert fake.exclusion_calls and inj in str(fake.exclusion_calls[-1])             # stored as text, verbatim
    # Import pathlib and re to read the source file.
    import pathlib, re
    # Read the source code of the repo file.
    text = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    # Find where the exclusion function starts.
    start = text.index("def _set_exclusion_v2")
    # Take the next 1500 characters as that function's body.
    block = text[start:start + 1500]
    # Check that the body uses a bound parameter.
    assert "%(" in block or "%s" in block                                              # a bound parameter
    # Check that the body does not build SQL by joining text.
    assert "+ reason" not in block and ".format(" not in block and not re.search(r"f[\"'].*(UPDATE|INSERT|MERGE)", block)


# Start the test for guardrail 33.3, which covers who may change data.
def test_g33_3(monkeypatch):
    # Set up the fake database with the baseline readings and the chart.
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR())
    # Build a valid exclusion request body.
    body = {"is_excluded": True, "code": "TOOL_CHANGE", "reason": "tool broke during the cut"}
    # Open a test client.
    with TestClient(app) as c:
        # Loop over four roles that are not allowed.
        for role in ("viewer", "operator", "read_only", ""):
            # Try to exclude a reading as that role.
            r = c.patch("/api/v1/measurements/1000/exclusion", json=body, headers={"X-User": "bob", "X-Role": role})
            # Check that it is refused with a 401 or 403 error.
            assert r.status_code in (401, 403), (role, r.status_code)
            # Try to freeze the limits as that role.
            r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": role})
            # Check that this is also refused.
            assert r.status_code in (401, 403), (role, r.status_code)
        # Check that a request with no identity at all is refused.
        assert c.patch("/api/v1/measurements/1000/exclusion", json=body).status_code in (401, 403)       # no token at all
    # Check that nothing was excluded or saved.
    assert fake.exclusion_calls == [] and fake.inserted_limits == []


# Start the test for guardrail 33.4, which checks that a failed recomputation keeps the old limits.
def test_g33_4(monkeypatch):
    # an earlier frozen row exists; a recomputation that fails with 422 leaves it untouched
    # Import the helper that builds a frozen limit row.
    from tests.test_charts_api import frozen_row
    # Create an older frozen limit row.
    old = frozen_row("2025-12-01 00:00", "2026-01-01 00:00", 1, cl=10.0, sigma=0.2)
    # Set up the fake database with only three readings and that old limit.
    fake = FakeRepo(monkeypatch, values=[10.0, 10.1, 9.9], chart=IMR(), limits=[old])
    # Turn all the safety guards on.
    guards_on(monkeypatch)
    # Copy the stored limits to compare later.
    rows_before = [dict(r) for r in fake.limits]
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze new limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused because there are too few points.
    assert r.status_code in (409, 422), r.text                                       # too few points
    # Check that the stored limits are unchanged and nothing was added.
    assert fake.limits == rows_before and fake.inserted_limits == []


# Start the test for guardrail 33.5, which covers the audit log.
def test_g33_5(monkeypatch):
    # Set up the fake database with the baseline readings and the chart.
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR(BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        # Check that a new limit was created.
        assert r.status_code == 201, r.text
        # Exclude one reading with a code and a reason.
        r2 = c.patch("/api/v1/measurements/1003/exclusion", json={"is_excluded": True, "code": "TOOL_CHANGE", "reason": "tool broke during the cut"}, headers=H)
        # Check that it succeeded.
        assert r2.status_code == 200, r2.text
    # Build a dictionary of audit entries by action.
    acts = {a["action"]: a for a in fake.audit_log}
    # Take the entry for freezing limits.
    fr = acts["LIMITS_FREEZE"]
    # Check that it names the user, the role and the chart.
    assert fr["actor"] == "alice" and fr["role"] == "quality_engineer" and fr["entity_id"] == 10
    # Check that it lists the new limits and no old limits.
    assert set(fr["details"]["new_limits"]) == {"limit_id", "cl", "ucl", "lcl"} and fr["details"]["old_limits"] is None   # no earlier row
    # Take the entry for setting an exclusion.
    ex = acts["EXCLUSION_SET"]
    # Check that it names the user, the reason and the code.
    assert ex["actor"] == "alice" and ex["details"]["reason"] == "tool broke during the cut" and ex["details"]["code"] == "TOOL_CHANGE"
    # Check that every audit entry has a query id.
    assert fake.audit_log and all("query_id" in a for a in fake.audit_log)             # the real repo stamps EVENT_AT on every audit row
    # Check that the real audit function stamps the time on every row.
    assert "EVENT_AT" in inspect.getsource(repo._insert_audit)


# Start the test for guardrail 33.6, which covers a process that is not stable.
def test_g33_6(monkeypatch):
    # Make 25 readings where five are far outside.
    vals = BASE[:20] + [30.0, 31.0, 29.5, 32.0, 30.5]                                 # 5 of 25 beyond the limits = 20 %, each with a recorded cause
    # Set up the fake database with those readings and the chart.
    fake = FakeRepo(monkeypatch, values=vals, chart=IMR())
    # Give the five far readings a recorded cause.
    fake.exclusion_reasons = {1020 + i: "tool broke during the cut" for i in range(5)}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the trial limits and read the data part.
        d = c.post(TRIAL).json()["data"]
    # Check that at least one reading was excluded.
    assert d["n_excluded"] >= 1
    # Work out the share of excluded readings.
    share = d["n_excluded"] / (d["n_used"] + d["n_excluded"])
    # Check that the not-stable warning appears only when more than 10 percent were excluded.
    assert ("PROCESS_NOT_STABLE" in d["warnings"]) is (share > 0.10)
    # Set up the fake database with normal readings only.
    FakeRepo(monkeypatch, values=BASE, chart=IMR())
    # Open a test client.
    with TestClient(app) as c:
        # Check that the not-stable warning does not appear.
        assert "PROCESS_NOT_STABLE" not in c.post(TRIAL).json()["data"]["warnings"]
