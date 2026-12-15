# Say that this file tests guardrail item 12, the percentile, one test per guardrail.
"""Guardrails item 12: Percentile. One test per guardrail: test_g12_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import pathlib to work with file paths.
import pathlib

# Import numpy to compare with its own percentile function.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the percentile route for parameter 1.
URL = "/api/v1/parameters/1/stats/percentile"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Work out the path of the app folder from this file's location.
APP = pathlib.Path(__file__).resolve().parents[2] / "app"


# Define a helper that calls the route with extra raw query text.
def _get(monkeypatch, values, query):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Join the usual query values into one query string.
    base = "&".join(f"{k}={v}" for k, v in Q.items())
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with that query string plus the extra text, and return the response.
        return c.get(f"{URL}?{base}{query}")


# Start the test for guardrail 12.1, which covers bad percentile values.
def test_g12_1(monkeypatch):
    # Loop over six bad requests such as out of range, not a number, text or missing.
    for q, named in (("&p=101", "101"), ("&p=-5", "-5"), ("&p=nan", "nan"), ("&p=abc", "abc"), ("&p=inf", "inf"), ("", "p")):
        # Call the route with that bad value.
        r = _get(monkeypatch, [1, 2, 3, 4, 5], q)
        # Check that the response is a 400 error, and show the details if not.
        assert r.status_code == 400, (q, r.status_code, r.text)
        # Read the response body.
        b = r.json()
        # Check that the body has a code and a detail, and the detail names the bad value.
        assert set(b) >= {"code", "detail"} and named.lower() in str(b["detail"]).lower(), (q, b)


# Start the test for guardrail 12.2, which covers too few readings.
def test_g12_2(monkeypatch):
    # Loop over an empty list and a single reading.
    for vals in ([], [3.0]):
        # Call the route for the 50th percentile.
        r = _get(monkeypatch, vals, "&p=50")
        # Check that it is a 422 error saying not enough data.
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA", vals
    # Check that two readings are enough.
    assert _get(monkeypatch, [3.0, 5.0], "&p=50").status_code == 200


# Start the test for guardrail 12.3, which covers different ways to write a percentile.
def test_g12_3(monkeypatch):
    # Get the 25th percentile written as 25.
    a = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25").json()["data"]["values"][0]["value"]
    # Get the 25th percentile written as 25.0.
    b = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25.0").json()["data"]["values"][0]["value"]
    # Check that both give the same answer of 2.0.
    assert a == b == 2.0
    # Call the route with the percent sign written as 25%.
    r = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25%25")
    # Check that it is a 400 error that shows the bad text.
    assert r.status_code == 400 and "25%" in r.json()["detail"]
    # Call the route with two percentiles, 25 and 75.
    r = _get(monkeypatch, [1, 2, 3, 4, 5], "&p=25&p=75")
    # Check that both values come back in order, 2.0 and 4.0.
    assert [v["value"] for v in r.json()["data"]["values"]] == [2.0, 4.0]


# Start the test for guardrail 12.4, which checks that the code uses the standard percentile method.
def test_g12_4():
    # Say that no code may use a percentile method other than the linear one.
    """No module calls numpy.percentile / quantile with a method other than the product's linear (type 7)."""
    # Start an empty list of problems found.
    bad = []
    # Loop over every Python file in the app folder.
    for path in APP.rglob("*.py"):
        # Walk through every part of the code tree of that file.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            # Check whether this part is a call to a numpy percentile or quantile function.
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in ("percentile", "quantile", "nanpercentile", "nanquantile") \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id in ("np", "numpy"):
                # Collect the keyword arguments of the call by name.
                kw = {k.arg: k.value for k in node.keywords}
                # Loop over the two argument names that choose the method.
                for key in ("method", "interpolation"):
                    # Check whether the method is given and it is not the linear one.
                    if key in kw and not (isinstance(kw[key], ast.Constant) and kw[key].value == "linear"):
                        # If so, record the file and the line number.
                        bad.append(f"{path.relative_to(APP)}:{node.lineno}")
    # Check that no problem was found.
    assert bad == [], bad
    # the shared function agrees with numpy's default on a spread of ps
    # Import the shared basic statistics module here.
    from app.spc import basic_stats
    # Make 57 random readings with a fixed seed.
    x = np.random.default_rng(1).normal(size=57)
    # Get five percentiles from the shared function.
    res = basic_stats.percentile(x, [5, 25, 50, 75, 95])
    # Check that they match numpy's own percentiles very closely.
    assert np.allclose([v.value for v in res.values], np.percentile(x, [5, 25, 50, 75, 95]), rtol=0, atol=1e-12)
    # Get the quartiles from the shared function.
    q = basic_stats.quartiles_and_iqr(x)
    # Check that the quartiles equal the 25th and 75th percentiles.
    assert abs(q.q1 - res.values[1].value) < 1e-12 and abs(q.q3 - res.values[3].value) < 1e-12


# Start the test for guardrail 12.5, which covers bad numbers in the data.
def test_g12_5(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 4.0, 5.0], "&p=50")
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that five readings were used, the median is 3.0 and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 5 and d["values"][0]["value"] == 3.0 and m["n_null"] == 2
