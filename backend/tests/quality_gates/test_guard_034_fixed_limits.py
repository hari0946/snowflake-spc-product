# Say that this file tests guardrail item 34, the fixed limits of Phase II.
"""Guardrails item 34: Fixed limits (Phase II). One test per guardrail: test_g34_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json
# Import pathlib to work with file paths.
import pathlib

# Import pandas to check for missing values.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the app settings module.
from app import appconfig
# Import the error for a failed precondition.
from app.errors import PreconditionFailed
# Import the FastAPI app that is under test.
from app.main import app
# Import the charts service under a short name.
from app.services import charts as ch
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper from another test file.
from tests.test_charts_api import Q, frozen_row
# Import the request body, the quality engineer headers and the revise setup helper.
from tests.test_logic_routes import BODY, QE, revise_setup

# Store the address of the signals route for chart 10.
SIG = "/api/v1/charts/10/signals"
# Store twelve readings that include one far-out value.
VALS = [10.0, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.0, 10.2, 12.5, 10.1, 9.8]


# Start the test for guardrail 34.1, which covers a chart with no frozen limits.
def test_g34_1(monkeypatch):
    # Set up the fake database with the readings and a chart but no limits.
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row())
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals.
        r = c.get(SIG, params=Q)
    # Check that it is a 409 error saying the limits are not frozen.
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"
    # Check that nothing was written to the signals table.
    assert set(r.json()) == {"code", "detail"} and fake.signal_calls == [] and fake.stored_signals == []       # nothing reaches CTRL_SIGNAL


# Start the test for guardrail 34.2, which covers the comparison setting.
def test_g34_2(monkeypatch):
    # Loop over five bad comparison settings.
    for bad in ("sloppy", "", "STRICT", None, 1):
        # Set the app settings with that bad value.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": bad}))
        # Expect a configuration error in the next block.
        with pytest.raises(appconfig.AppConfigError):
            # Ask for the limit comparison setting.
            appconfig.get_limit_comparison()
    # Loop over the two good settings.
    for ok in ("strict", "inclusive"):
        # Set the app settings with that good value.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": ok}))
        # Check that the setting is returned exactly.
        assert appconfig.get_limit_comparison() == ok
    # Set the app settings with no comparison key.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    # Check that the default is strict.
    assert appconfig.get_limit_comparison() == "strict"                                # the documented default only when the key is absent
    # Set the app settings with a bad comparison value.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": "bogus"}))
    # Set up the fake database with readings, a chart and a frozen limit.
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    # Set the app settings with the bad comparison value again.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": "bogus"}))
    # Open a test client that returns server errors as responses.
    with TestClient(app, raise_server_exceptions=False) as c:
        # Ask for the signals.
        r = c.get(SIG, params=Q)
    # Check that it fails with an error and writes nothing, instead of using a silent default.
    assert r.status_code >= 400 and fake.stored_signals == []                          # a config error, never a silent default


# Start the test for guardrail 34.3, which covers limit versions that overlap or leave a gap.
def test_g34_3(monkeypatch):
    # Create a limit that ends at 6 am.
    a = frozen_row("2026-01-01 00:00", "2026-01-01 06:00", 1, cl=10.0, sigma=0.2)
    # Create a second limit that starts at 4 am, which overlaps the first.
    overlapping = frozen_row("2026-01-01 04:00", None, 2, cl=10.0, sigma=0.2)
    # Create a second limit that starts at 8 am, which leaves a gap.
    gapped = frozen_row("2026-01-01 08:00", None, 3, cl=10.0, sigma=0.2)
    # Loop over the overlapping and the gapped second limit.
    for second, what in ((overlapping, "overlap"), (gapped, "gap")):
        # Set up the fake database with the first limit and that second one.
        fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[a, second])
        # Open a test client.
        with TestClient(app) as c:
            # Ask for the signals.
            r = c.get(SIG, params=Q)
        # Check that it is a 409 error about a limits version conflict.
        assert r.status_code == 409 and r.json()["code"] == "LIMITS_VERSION_CONFLICT", (what, r.text)
        # Check that nothing was written.
        assert fake.stored_signals == []
    # Create a second limit that starts exactly where the first ends.
    contiguous = frozen_row("2026-01-01 06:00", None, 4, cl=10.0, sigma=0.2)
    # Set up the fake database with the two continuous limits.
    FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[a, contiguous])
    # Open a test client.
    with TestClient(app) as c:
        # Check that continuous limits are accepted.
        assert c.get(SIG, params=Q).status_code == 200
    # Expect a precondition error in the next block.
    with pytest.raises(PreconditionFailed):
        # Check two open-ended limits at once, which is not allowed.
        ch.check_limit_versions([{"LIMIT_ID": 1, "VALID_FROM": "2026-01-01", "VALID_TO": None}, {"LIMIT_ID": 2, "VALID_FROM": "2026-02-01", "VALID_TO": None}])


# Start the test for guardrail 34.4, which covers retrying the same window.
def test_g34_4(monkeypatch):
    # Set up the fake database with the readings, a chart and one frozen limit.
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals the first time.
        r1 = c.get(SIG, params=Q)
        # Remember the signals that were stored.
        first = list(fake.stored_signals)
        # Ask for the signals again for the same window.
        r2 = c.get(SIG, params=Q)                                                      # a retry of the same window
    # Define a helper that sorts signals into a comparable key.
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"], x["limit_id"]) for x in rows)       # noqa: E731  (detected_at differs per run)
    # Check that both calls succeeded and stored the same signals.
    assert r1.status_code == r2.status_code == 200 and first and key(fake.stored_signals) == key(first) and len(fake.stored_signals) == len(first)
    # Check that exactly two writes happened and each replaces its window.
    assert len(fake.signal_calls) == 2 and all(call[2] is not None for call in fake.signal_calls)    # each write replaces its window
    # Check that both responses show the same signals.
    assert key(r1.json()["data"]["signals"]) == key(r2.json()["data"]["signals"])
    # only repo.insert_signals writes CTRL_SIGNAL
    # Find the root folder of the app code.
    root = pathlib.Path(ch.__file__).resolve().parents[1]
    # List every file that inserts into the signals table.
    writers = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if "INSERT INTO CTRL_SIGNAL" in p.read_text(encoding="utf8").upper().replace("INSERT  INTO", "INSERT INTO")]
    # Check that only the repo file writes signals.
    assert writers == ["db/repo.py"]


# Start the test for guardrail 34.5, which covers revising limits.
def test_g34_5(monkeypatch):
    # Set up the fake database and the client for a limit revision.
    fake, c = revise_setup(monkeypatch)
    # Open the client.
    with c:
        # Check that revising without an identity is refused with a 401 error.
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY).status_code == 401                                    # no identity
        # Check that an operator is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        # Check that an empty justification is refused with a 400 error.
        assert c.post("/api/v1/charts/10/limits/revise", json={**BODY, "justification": ""}, headers=QE).status_code == 400
        # Check that a short justification is also refused.
        assert c.post("/api/v1/charts/10/limits/revise", json={**BODY, "justification": "short"}, headers=QE).status_code == 400
        # Check that no revision was logged by the refused requests.
        assert fake.audit_log == [] or all(a["action"] != "LIMITS_REVISE" for a in fake.audit_log)
        # Send a valid revision as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    # Check that it succeeded.
    assert r.status_code in (200, 201, 202), r.text
    # Find the audit entries about the revision.
    entry = [a for a in fake.audit_log if "REVIS" in a["action"]]
    # Check that an entry exists with a user and details.
    assert entry and entry[-1]["actor"] and entry[-1]["details"]


# Start the test for guardrail 34.6, which covers bad numbers in the data.
def test_g34_6(monkeypatch):
    # Make readings that include a not-a-number and an infinite value.
    vals = VALS[:4] + [float("nan")] + VALS[5:9] + [float("inf")] + VALS[9:]
    # Set up the fake database with those readings, a chart and one frozen limit.
    FakeRepo(monkeypatch, values=vals, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals.
        r = c.get(SIG, params=Q)
    # Check that it succeeded and two bad values were counted.
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    # Check that no signal has a missing value.
    assert all(s.get("value") is None or pd.notna(s.get("value")) for s in r.json()["data"]["signals"])
