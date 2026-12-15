# Say that this file tests guardrail item 55, the pre-control chart.
"""Guardrails item 55: Pre-control chart. One test per guardrail: test_g55_<n>."""
# Import inspect to read source code.
import inspect
# Import pathlib to read the repo source file.
import pathlib

# Import numpy to check numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the repo module, which holds the database functions.
from app.db import repo
# Import the FastAPI app that is under test.
from app.main import app
# Import the pre-control chart function under the short name pc.
from app.spc.charts_variables import pre_control_chart as pc
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the pre-control route for parameter 1.
URL = "/api/v1/parameters/1/pre-control"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Store the headers of an operator.
OP = {"X-User": "olga", "X-Role": "operator"}


# Define a helper that calls the route with readings, a method, headers and parameter overrides.
def _call(monkeypatch, values, method="get", url=URL, headers=None, events=(), **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the spec limits.
    fake.parameter_overrides = overrides
    # Give the fake database the events to use.
    fake.events = list(events)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request with the chosen method.
        r = c.request(method.upper(), url, params=Q, headers=headers)
    # Return the response and the fake database.
    return r, fake


# Start the test for guardrail 55.1, which covers spec limits and the target.
def test_g55_1(monkeypatch):
    # Loop over two bad spec pairs, reversed and equal.
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        # Check that each is refused with a 400 error.
        assert _call(monkeypatch, [13.0], LSL=lsl, USL=usl)[0].status_code == 400
    # Call the route with a one-sided spec and no target.
    r, _ = _call(monkeypatch, [13.0], LSL=8.0, USL=None, IS_ONE_SIDED=True, TARGET=None)
    # Check that it is a 409 error saying the target is missing.
    assert r.status_code == 409 and r.json()["code"] == "TARGET_MISSING"
    # Call the route with an upper limit only and a target of 10.
    d = _call(monkeypatch, [11.0, 17.0], LSL=None, USL=20.0, IS_ONE_SIDED=True, TARGET=10.0)[0].json()["data"]
    # Check that the high line is halfway between the target and the limit.
    assert d["pc_high"] == 15.0 and d["pc_low"] is None                              # halfway between the target (10) and the limit (20)
    # Call the route with a lower limit only and a target of 10.
    d = _call(monkeypatch, [11.0], LSL=2.0, USL=None, IS_ONE_SIDED=True, TARGET=10.0)[0].json()["data"]
    # Check that the low line is halfway and there is no high line.
    assert d["pc_low"] == 6.0 and d["pc_high"] is None


# Start the test for guardrail 55.2, which covers bad spec values.
def test_g55_2(monkeypatch):
    # Loop over three bad values.
    for bad in (float("nan"), float("inf"), "abc"):
        # Call the route with that bad lower limit.
        r, _ = _call(monkeypatch, [13.0], LSL=bad, USL=19.0)
        # Check that it is a 400 invalid-input error.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
        # Call the route with that bad upper limit.
        r, _ = _call(monkeypatch, [13.0], LSL=8.0, USL=bad)
        # Check that it is also a 400 error.
        assert r.status_code == 400, bad
    # Call the route with good limits and read the data part.
    d = _call(monkeypatch, [13.0], LSL=8.0, USL=19.0)[0].json()["data"]
    # Check that the lines are the standard quarter points and the spec width is positive.
    assert (d["pc_low"], d["pc_high"]) == (10.75, 16.25) and 19.0 - 8.0 > 0


# Start the test for guardrail 55.3, which checks that pre-control never writes signals.
def test_g55_3(monkeypatch):
    # Send a request to log the decisions as an operator.
    r, fake = _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers=OP, LSL=8.0, USL=19.0)
    # Check that it was created.
    assert r.status_code == 201, r.text
    # Check that no signals were written.
    assert fake.signal_calls == [] and fake.stored_signals == []                      # insert_signals is never called
    # Check that the last logged decision is qualified and the count matches.
    assert [x["decision"] for x in fake.precontrol_log][-1] == "qualified" and r.json()["data"]["n_logged"] == len(fake.precontrol_log) >= 5
    # Read the source code of the repo file.
    src = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    # Take the part of the source that inserts pre-control decisions.
    text = src[src.index("async def insert_precontrol_decisions"):][:1200].split("async def insert_notice")[0]
    # Take only the statements and not the docstring.
    sql = text[text.index("def work"):]                                                # the statements, not the docstring
    # Check that the statements use the pre-control table and not the signals table.
    assert "CTRL_SIGNAL" not in sql and "INSERT INTO CTRL_PRECONTROL_DECISION" in sql
    # Call the route for reading only.
    r, fake = _call(monkeypatch, [13.0], method="get", LSL=8.0, USL=19.0)               # the GET stores nothing at all
    # Check that it succeeded and stored nothing.
    assert r.status_code == 200 and fake.precontrol_log == []


# Start the test for guardrail 55.4, which covers breaks in the production.
def test_g55_4():
    # Make readings with two yellow readings in a row after five good ones.
    vals = [13.0] * 5 + [17.0, 17.5] + [13.0] * 3                                      # qualified, then a yellow-yellow pair across a break
    # Make segment numbers where a break falls between the two yellow readings.
    seg = [0] * 5 + [0, 1] + [1] * 3
    # Work out the decisions without the break.
    a = pc(vals, 8.0, 19.0)
    # Work out the decisions with the break.
    b = pc(vals, 8.0, 19.0, None, seg)
    # Check that without the break the pair is judged and an adjust decision appears.
    assert any(d == "adjust" for _, d in a.decisions)                                  # without the break the pair is judged
    # Check that with the break no adjust or stop decision appears.
    assert not any(d in ("adjust", "stop_variation") for _, d in b.decisions)          # a pair across the break is rejected
    # Check that after the break the process must qualify again.
    assert [d for i, d in b.decisions if i >= 7] == ["qualifying"] * 3                 # and the process must qualify again
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Try to give segments of the wrong length.
        pc(vals, 8.0, 19.0, None, [0, 1])


# Start the test for guardrail 55.4b, which covers events in the route.
def test_g55_4b(monkeypatch):
    # Create a changeover event between the two yellow readings.
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:05:30", None, None)]
    # Make readings with a yellow pair around the event.
    vals = [13.0] * 5 + [17.0, 17.5, 13.0, 13.0, 13.0]
    # Call the route with the event and read the data part.
    d = _call(monkeypatch, vals, events=ev, LSL=8.0, USL=19.0)[0].json()["data"]
    # Check that no adjust or stop decision appears across the changeover.
    assert not any(x["decision"] in ("adjust", "stop_variation") for x in d["decisions"])


# Start the test for guardrail 55.5, which covers bad numbers in the data.
def test_g55_5(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r, _ = _call(monkeypatch, [13.0, float("nan"), 13.0, float("inf"), 13.0, 13.0, 13.0, 13.0], LSL=8.0, USL=19.0)
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that two bad readings were counted, six points remain and all have real values.
    assert m["n_null"] == 2 and len(d["points"]) == 6 and all(np.isfinite(p["value"]) for p in d["points"])


# Start the test for guardrail 55.6, which covers logging and who may do it.
def test_g55_6(monkeypatch):
    # Send a request to log the decisions as an operator.
    r, fake = _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers=OP, LSL=8.0, USL=19.0)
    # Check that it was created.
    assert r.status_code == 201
    # Check that decisions were logged and each names the operator.
    assert fake.precontrol_log and all(x["logged_by"] == "olga" for x in fake.precontrol_log)
    # Check that the audit log shows the operator.
    assert [a["actor"] for a in fake.audit_log if a["action"] == "PRECONTROL_LOGGED"] == ["olga"]
    # Check that logging with no identity is refused with a 401 error.
    assert _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", LSL=8.0, USL=19.0)[0].status_code == 401
    # Check that a viewer is refused with a 403 error.
    assert _call(monkeypatch, [13.0] * 6, method="post", url=URL + "/log", headers={"X-User": "v", "X-Role": "viewer"}, LSL=8.0, USL=19.0)[0].status_code == 403
    # Read the source code of the repo file.
    src = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    # Take the part of the source that inserts pre-control decisions.
    block = src[src.index("async def insert_precontrol_decisions"):][:1200]
    # Check that the SQL uses bound parameters and does not build text.
    assert "%(p)s" in block and "%(d)s" in block and ".format(" not in block and "+ r[" not in block      # bound parameters only
