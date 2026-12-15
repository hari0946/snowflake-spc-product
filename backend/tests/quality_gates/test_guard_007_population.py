# Say that this file tests guardrail item 7, the population variance and standard deviation.
"""Guardrails item 7: Population variance and standard deviation. One test per guardrail: test_g7_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import pathlib to work with file paths.
import pathlib

# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the population variance route for parameter 1.
URL = "/api/v1/parameters/1/stats/population-variance"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Work out the path of the app folder from this file's location.
APP = pathlib.Path(__file__).resolve().parents[2] / "app"
# List the names of the population functions that most code must not use.
FORBIDDEN = {"population_variance_and_standard_deviation", "PopulationResult", "variance_pop", "stddev_pop"}
# List the three files that are allowed to use those names.
ALLOWED = {APP / "spc" / "basic_stats.py", APP / "services" / "basic_stats.py", APP / "models" / "basic_stats.py"}


# Define a helper that calls the route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Define a helper that finds which forbidden names a file uses.
def _uses(path: pathlib.Path) -> set[str]:
    # Start an empty set for the names found.
    found = set()
    # Read the file and walk through every part of its code tree.
    for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
        # Check whether this part is a plain name.
        if isinstance(node, ast.Name):
            # If so, remember the name.
            found.add(node.id)
        # Otherwise check whether it is an attribute such as a dot name.
        elif isinstance(node, ast.Attribute):
            # If so, remember the attribute name.
            found.add(node.attr)
        # Otherwise check whether it is an import name.
        elif isinstance(node, ast.alias):
            # If so, remember the last part of the imported name.
            found.add(node.name.split(".")[-1])
        # Otherwise check whether it is a function argument.
        elif isinstance(node, ast.arg):
            # If so, remember the argument name.
            found.add(node.arg)
    # Return only the names that are forbidden.
    return found & FORBIDDEN


# Start the test for guardrail 7.1, which checks that no other code uses the population form.
def test_g7_1():
    # Start an empty dictionary for files that break the rule.
    offenders = {}
    # Loop over every Python file in the app folder.
    for path in APP.rglob("*.py"):
        # Check whether the file is one of the allowed ones.
        if path in ALLOWED:
            # If so, skip it.
            continue
        # Find the forbidden names in this file.
        hit = _uses(path)
        # Check whether any were found.
        if hit:
            # If so, record the file and the names.
            offenders[str(path.relative_to(APP))] = sorted(hit)
    # Check that no file broke the rule.
    assert offenders == {}, offenders                       # limits, capability, charts, msa, ...: none may touch the population form
    # Loop over five important calculation files.
    for name in ("capability.py", "charts.py", "charts_variables.py", "sigma.py", "subgroups.py"):
        # Check that each of them exists, which proves the scan covered them.
        assert (APP / "spc" / name).exists()                # the scan really covered the limit/capability modules
    # Read the source of the sigma file.
    sigma_src = (APP / "spc" / "sigma.py").read_text(encoding="utf8")
    # Check that the word population does not appear in it, apart from one allowed phrase.
    assert "population" not in sigma_src.lower().replace("population-free", "")


# Start the test for guardrail 7.2, which covers the normal case.
def test_g7_2(monkeypatch):
    # Call the route with eight known readings.
    r = _get(monkeypatch, [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that it succeeded and the basis is population.
    assert r.status_code == 200 and d["basis"] == "population"
    # Check that the population variance is 4.0 and the standard deviation is 2.0.
    assert d["variance_pop"] == 4.0 and d["stddev_pop"] == 2.0
    # Check that the sample variance is present and different from the population one.
    assert d["variance_sample"] is not None and d["variance_sample"] != d["variance_pop"]


# Start the test for guardrail 7.3, which covers no data and one reading.
def test_g7_3(monkeypatch):
    # Call the route with no readings.
    r = _get(monkeypatch, [])
    # Check that the response is a 422 error saying there is not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with a single reading.
    r = _get(monkeypatch, [6.5])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the variance and standard deviation are both zero.
    assert r.status_code == 200 and d["variance_pop"] == 0.0 and d["stddev_pop"] == 0.0
    # Check that the hint says single reading and the basis is population.
    assert d["hint"] == "single reading" and d["basis"] == "population"


# Start the test for guardrail 7.4, which covers bad numbers in the data.
def test_g7_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), float("-inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that the variance is 8 over 3 and three bad values were counted.
    assert r.status_code == 200 and d["variance_pop"] == (8.0 / 3.0) and m["n_null"] == 3
