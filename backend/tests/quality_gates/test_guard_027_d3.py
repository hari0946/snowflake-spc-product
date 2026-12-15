# Say that this file tests guardrail item 27, the d3 constant.
"""Guardrails item 27: d3(n). One test per guardrail: test_g27_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import pathlib to work with file paths.
import pathlib

# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module under test.
from app.spc import constants
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Work out the path of the app folder from this file's location.
APP = pathlib.Path(__file__).resolve().parents[2] / "app"
# Store the fingerprint that the constants table must match.
PINNED = {"v1": "74e45f7a4560ea29ae2df620da332521a28dfdb0635bfb482634d363434b184c"}


# Start the test for guardrail 27.1, which covers bad sizes.
def test_g27_1():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over six bad sizes.
        for n in ("1", "0", "2.5", "abc", "26", "100"):
            # Ask the constants route for that size.
            r = c.get(f"/api/v1/constants/{n}")
            # Check that each is a 400 error.
            assert r.status_code == 400, n
        # Ask for size 7 and read the data part.
        d = c.get("/api/v1/constants/7").json()["data"]
        # Check that d3 matches the module's value.
        assert d["d3"] == constants.d3(7)
    # Loop over five bad sizes for the pure function.
    for bad in (1, 0, 26, 2.5, "3"):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for d3 with that bad size.
            constants.d3(bad)


# Start the test for guardrail 27.2, which checks that a failed calculation aborts the load.
def test_g27_2(monkeypatch):
    # a failed tolerance aborts the load: the build raises and nothing partial is committed
    # Keep the live tables to compare with later.
    before = constants._TABLES
    # Keep the real function that works out the expected squared range.
    real = constants._expected_range_squared
    # Start a list that records which sizes were asked for.
    calls = []

    # Define a replacement that fails for size 6.
    def flaky(n):
        # Record the size that was asked for.
        calls.append(n)
        # Check whether the size is 6.
        if n == 6:
            # If so, raise a seed error saying it did not converge.
            raise constants.ConstantsSeedError("did not converge")
        # For other sizes, return the real value.
        return real(n)

    # Replace the real function with the failing one.
    monkeypatch.setattr(constants, "_expected_range_squared", flaky)
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError):
        # Try to build the tables.
        constants._build()
    # Check that the live tables were not touched and size 6 was reached.
    assert constants._TABLES is before and 6 in calls                              # the live table object is untouched
    # Check that the tolerance is 1e-10.
    assert constants.SEED_TOLERANCE == 1e-10
    # Undo the patch so the real function is back.
    monkeypatch.undo()
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError):
        # Check a value whose error is above the tolerance, which must be refused.
        constants._checked((2.0, 5e-9), "d3 integral")                              # error above 1e-10 is refused
    # Check that a value with a tiny error is accepted.
    assert constants._checked((2.0, 5e-11), "d3 integral") == 2.0


# Start the test for guardrail 27.3, which covers round-off errors.
def test_g27_3(monkeypatch):
    # Replace the expected value with one that is slightly too small.
    monkeypatch.setattr(constants, "_expected_range_squared", lambda n: constants._d2(n) ** 2 - 1e-9)    # E[W^2] - d2^2 < 0 from round-off
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError) as e:
        # Try to build the tables.
        constants._build()
    # Check that the error says the value cannot be seeded, instead of taking a square root of a negative number.
    assert "cannot be seeded" in str(e.value)                                       # a controlled error, never sqrt of a negative
    # Undo the patch so the real function is back.
    monkeypatch.undo()
    # Check that d3 is positive for every size from 2 to 25.
    assert all(constants.d3(n) > 0 for n in range(2, 26))


# Start the test for guardrail 27.4, which checks that frozen limits keep their constants version.
def test_g27_4(monkeypatch):
    # Check that the table fingerprint equals the pinned one for this version.
    assert constants.table_fingerprint() == PINNED[constants.CONSTANTS_VERSION]   # new values need a new CONSTANTS_VERSION (and a new pin)
    # Import pandas here again.
    import pandas as pd
    # Set up the fake database with 100 readings and an X-bar and R chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.5 + (i // 5) * 0.1 for i in range(100)],
                    # Continue with the chart settings and the baseline start.
                    chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                                    # Finish the chart settings with the baseline end.
                                    BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits and check that a new limit was created.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201
    # Take the saved limit row.
    stored = fake.inserted_limits[0]
    # Check that it stored the constants version v1.
    assert stored["constants_version"] == "v1"
    # Remember the upper limit and the centre line.
    ucl, cl = stored["ucl"], stored["cl"]
    # the table is later "updated" (a new version): the frozen row keeps its numbers and its version
    # Pretend the constants version changes to v2.
    monkeypatch.setattr(constants, "CONSTANTS_VERSION", "v2")
    # Check that the saved limit keeps version v1 and its old numbers.
    assert fake.inserted_limits[0]["constants_version"] == "v1" and fake.inserted_limits[0]["ucl"] == ucl and fake.inserted_limits[0]["cl"] == cl


# Start the test for guardrail 27.5, which checks that requests cannot carry constants.
def test_g27_5():
    # Start an empty list of problems found.
    bodies = []
    # Loop over every Python file in the models folder.
    for path in (APP / "models").rglob("*.py"):
        # Walk through every part of the code tree of the file.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            # Check whether this part is a request model class.
            if isinstance(node, ast.ClassDef) and node.name.endswith(("In", "Body", "Request")):
                # Loop over the fields of that class.
                for stmt in node.body:
                    # Check whether the field has a type and a plain name.
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        # Check whether the field name is one of the constants names.
                        if stmt.target.id.lower() in {"d2", "d3", "c4", "a2", "a3", "d3_factor", "d4", "b3", "b4", "e2", "constants", "factors"}:
                            # If so, record the file, the class and the field.
                            bodies.append(f"{path.name}:{node.name}.{stmt.target.id}")
    # Check that no request model carries constants.
    assert bodies == [], bodies                                                      # no request body carries constants
    # Open a test client.
    with TestClient(app) as c:
        # Read the API description from the app.
        schema = c.get("/openapi.json").json()
        # Loop over every address in the description.
        for path, ops in schema["paths"].items():
            # Check whether the address belongs to the constants routes.
            if path.startswith("/api/v1/constants"):
                # Check that these routes only allow reading.
                assert set(ops) == {"get"}, (path, set(ops))
