# Say that this file tests guardrail item 28, the c4 constant.
"""Guardrails item 28: c4(n). One test per guardrail: test_g28_<n>."""
# Import ast to read Python code as a tree.
import ast
# Import math for number checks and the gamma function.
import math
# Import pathlib to work with file paths.
import pathlib

# Import numpy to work with numbers.
import numpy as np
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


# Start the test for guardrail 28.1, which covers bad sizes.
def test_g28_1():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over seven bad sizes.
        for n in ("1", "0", "-2", "nan", "abc", "2.5", ""):
            # Ask the c4 route for that size.
            r = c.get("/api/v1/constants/c4", params={"n": n})
            # Check that it is a 400 invalid-input error, and show the size if not.
            assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
        # Check that size 2 works.
        assert c.get("/api/v1/constants/c4", params={"n": 2}).status_code == 200
    # Loop over seven bad sizes for the pure function.
    for bad in (1, 0, -3, float("nan"), "5", 2.5, None):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for the exact c4 with that bad size.
            constants.c4_exact(bad)


# Start the test for guardrail 28.2, which covers very large sizes.
def test_g28_2():
    # Loop over three large sizes.
    for n in (5000, 100000, 10 ** 7):
        # Work out the exact c4 for that size.
        v = constants.c4_exact(n)
        # Check that it is a finite number between 0 and 1.
        assert math.isfinite(v) and 0.0 < v < 1.0, n
    # Check that the value for 5000 is close to a known approximation.
    assert abs(constants.c4_exact(5000) - (1 - 1 / (4 * 5000) - 7 / (32 * 5000 ** 2))) < 1e-9
    # the direct gamma function is never called by the constants code (it overflows above n of about 340)
    # Loop over every Python file in the spc folder.
    for path in (APP / "spc").rglob("*.py"):
        # Check whether this file is the supporting file, which may use gamma for a small argument.
        if path.name in ("supporting.py",):                                          # Weibull MTTF uses gamma(1 + 1/beta): a small argument
            # If so, skip it.
            continue
        # Walk through every part of the code tree of the file.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            # Check whether this part is a function call.
            if isinstance(node, ast.Call):
                # Get the function being called.
                f = node.func
                # Work out the name of that function.
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                # Check that nobody calls the plain gamma function, which overflows for large numbers.
                assert name != "gamma", f"{path.name}:{node.lineno} calls {name}"
    # Expect an overflow error in the next block.
    with pytest.raises(OverflowError):
        # Show that gamma of 400 overflows, which is why the guard exists.
        math.gamma(400)                                                              # shows why the guard exists


# Start the test for guardrail 28.3, which covers extreme sizes.
def test_g28_3():
    # Loop over eleven sizes from tiny to huge.
    for n in (2, 5, 25, 340, 1000, 1001, 10 ** 5, 10 ** 8, 10 ** 12, 10 ** 15, 10 ** 18):
        # Work out the exact c4 for that size.
        v = constants.c4_exact(n)
        # Check that it is below 1, not equal to 1, and above 0.79.
        assert v < 1.0 and v != 1.0 and v > 0.79, n
    # Work out c4 for five growing sizes.
    xs = [constants.c4_exact(n) for n in (10, 100, 1000, 10 ** 4, 10 ** 6)]
    # Check that the values keep increasing as the size grows.
    assert xs == sorted(xs)                                                          # still increasing with n


# Start the test for guardrail 28.4, which checks there is only one c4 implementation.
def test_g28_4():
    # Explain that A3, B3, B4 and the sigma estimates all take c4 from the constants module.
    """A3, B3, B4 and sigma estimates all take c4 from constants; no second implementation of the log-gamma ratio exists."""
    # List the log-gamma function names that other files must not use.
    forbidden = {"gammaln", "lgamma"}
    # Start an empty list of files that break the rule.
    offenders = []
    # Loop over every Python file in the app folder.
    for path in APP.rglob("*.py"):
        # Check whether the file is the constants file itself.
        if path.name == "constants.py":
            # If so, skip it.
            continue
        # Walk through every part of the code tree of the file.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            # Check whether this part uses a forbidden function name as an attribute.
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                # If so, record the file and the line.
                offenders.append(f"{path.relative_to(APP)}:{node.lineno}")
            # Check whether this part imports a forbidden name.
            if isinstance(node, ast.alias) and node.name.split(".")[-1] in forbidden:
                # If so, record the file and the line.
                offenders.append(f"{path.relative_to(APP)}:{node.lineno}")
            # Check whether this part defines another c4 function.
            if isinstance(node, ast.FunctionDef) and node.name in ("c4", "c4_n", "_c4", "c4_exact", "c4_of"):
                # Check whether the file is not the subgroups file, which only has a one-line wrapper.
                if path.name != "subgroups.py":                                        # c4_n there is a one-line wrapper of constants.c4_exact
                    # If so, record the file, the line and the function name.
                    offenders.append(f"{path.relative_to(APP)}:{node.lineno} def {node.name}")
    # Check that no file broke the rule.
    assert offenders == [], offenders
    # Import the subgroups module under a short name.
    from app.spc import subgroups as sg
    # Check that the wrapper gives the same answers as the exact function.
    assert sg.c4_n(7) == constants.c4_exact(7) and sg.c4_n(30) == constants.c4_exact(30)
    # Take A3, B3 and B4 for size 10 from the subgroups module.
    a3, b3, b4 = sg.a2_and_a3(10)[1], sg.b3_and_b4(10)[0], sg.b3_and_b4(10)[1]
    # Check that they equal the constants module's values.
    assert a3 == constants.A3(10) and b3 == constants.B3(10) and b4 == constants.B4(10)
    # Check that A3 for size 10 equals its formula with c4.
    assert abs(constants.A3(10) - 3 / (constants.c4(10) * math.sqrt(10))) < 1e-15


# Start the test for guardrail 28.5, which checks the constants version in responses.
def test_g28_5():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over three constants routes, with different sizes.
        for url, params in (("/api/v1/constants/c4", {"n": 12}), ("/api/v1/constants/7", None), ("/api/v1/constants/c4", {"n": 100000})):
            # Call that route.
            r = c.get(url, params=params)
            # Check that it succeeded and shows the current constants version.
            assert r.status_code == 200 and r.json()["meta"]["constants_version"] == constants.CONSTANTS_VERSION, url
