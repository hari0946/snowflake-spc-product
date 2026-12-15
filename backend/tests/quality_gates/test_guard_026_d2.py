# Say that this file tests guardrail item 26, the d2 constant.
"""Guardrails item 26: d2(n). One test per guardrail: test_g26_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import pathlib to work with file paths.
import pathlib

# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module under test.
from app.spc import constants

# Work out the path of the app folder from this file's location.
APP = pathlib.Path(__file__).resolve().parents[2] / "app"


# Start the test for guardrail 26.1, which covers bad sizes.
def test_g26_1():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five bad sizes.
        for n in ("1", "0", "-4", "2.5", "x"):
            # Ask the constants route for that size.
            r = c.get(f"/api/v1/constants/{n}")
            # Check that it is a 400 invalid-input error, and show the size if not.
            assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
        # Ask for size 26, which is above the table.
        r = c.get("/api/v1/constants/26")
        # Check that the message mentions the S-based sigma.
        assert r.status_code == 400 and "S" in r.json()["detail"] and "S-based sigma" in r.json()["detail"]
        # Check that size 25 still works.
        assert c.get("/api/v1/constants/25").status_code == 200


# Start the test for guardrail 26.2, which checks that no code hard-codes the constants.
def test_g26_2():
    # Check that the constants version has a value.
    assert constants.CONSTANTS_VERSION
    # Start an empty list of problems found.
    hits = []
    # Loop over the api and services folders.
    for folder in ("api", "services"):
        # Loop over every Python file in that folder.
        for path in (APP / folder).rglob("*.py"):
            # Walk through every part of the code tree of the file.
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                # Check whether this part is a decimal number written in the code.
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    # Check whether the number is close to the d2 or z constants for sizes two or five.
                    if abs(node.value - 1.128) < 2e-3 or abs(node.value - 2.326) < 2e-3:
                        # If so, record the file, the line and the number.
                        hits.append(f"{path.relative_to(APP)}:{node.lineno} = {node.value}")
    # Check that no hard-coded constant was found.
    assert hits == [], hits                                                         # d2 / z values come from the constants module
    # Open a test client.
    with TestClient(app) as c:
        # Ask the constants route for size 2 and read the response.
        d = c.get("/api/v1/constants/2").json()
        # Check that the response shows the same constants version as the module.
        assert d["meta"]["constants_version"] == constants.CONSTANTS_VERSION and d["data"]["version"] == constants.CONSTANTS_VERSION


# Start the test for guardrail 26.3, which covers an integral that does not converge.
def test_g26_3(monkeypatch):
    # an integration that does not converge blocks the release: it raises, there is no approximate value
    # Replace the integration function with one that gives a poor result.
    monkeypatch.setattr(constants.integrate, "quad", lambda *a, **k: (1.128, 1e-3))
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError):
        # Try to work out d2 for size 2.
        constants._d2(2)
    # Undo the patch so the real function is back.
    monkeypatch.undo()
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError):
        # Check a pair of values that includes not-a-number.
        constants._checked((1.0, float("nan")), "x")
    # Expect a seed error in the next block.
    with pytest.raises(constants.ConstantsSeedError):
        # Check a pair of values that starts with not-a-number.
        constants._checked((float("nan"), 0.0), "x")
    # Check that the shipped table matches the published values.
    assert constants.published_table_mismatches() == []                           # the shipped table agrees with the published values
    # Check that d2 for size 2 matches its exact value and only reads the table.
    assert abs(constants.d2(2) - 2 / 3.141592653589793 ** 0.5) < 1e-10             # and run-time lookups only read the table


# Start the test for guardrail 26.4, which checks that constants cannot be changed through the API.
def test_g26_4():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over three constants addresses.
        for url in ("/api/v1/constants/5", "/api/v1/constants/c4", "/api/v1/constants"):
            # Loop over four methods that would change data.
            for method in ("put", "post", "patch", "delete"):
                # Send that request with a body.
                r = c.request(method.upper(), url, json={"d2": 1.0})
                # Check that each is refused with a 404 or 405 error.
                assert r.status_code in (404, 405), (method, url, r.status_code)
    # Import types to check for read-only mappings.
    import types
    # Check that the tables are read-only mappings.
    assert isinstance(constants._TABLES, types.MappingProxyType) and isinstance(constants._TABLES["d2"], types.MappingProxyType)
    # Expect a type error in the next block.
    with pytest.raises(TypeError):
        # Try to change a value in the table.
        constants._TABLES["d2"][5] = 9.9


# Start the test for guardrail 26.5, which covers bad types for the size.
def test_g26_5():
    # Loop over seven bad size values, including text, decimals, none, true and a list.
    for bad in ("5", "5.0", 5.0, 5.5, None, True, [5]):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for d2 with that bad size.
            constants.d2(bad)
    # Check that a good size gives the table value.
    assert constants.d2(5) == constants._TABLES["d2"][5]
    # Import numpy for a type check.
    import numpy as np
    # Check that a numpy integer gives the same answer as a plain integer.
    assert constants.d2(np.int64(5)) == constants.d2(5)
