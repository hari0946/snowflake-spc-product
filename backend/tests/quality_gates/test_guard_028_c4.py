"""Guardrails item 28: c4(n). One test per guardrail: test_g28_<n>."""
import ast
import math
import pathlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import constants

APP = pathlib.Path(__file__).resolve().parents[2] / "app"


def test_g28_1():
    with TestClient(app) as c:
        for n in ("1", "0", "-2", "nan", "abc", "2.5", ""):
            r = c.get("/api/v1/constants/c4", params={"n": n})
            assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
        assert c.get("/api/v1/constants/c4", params={"n": 2}).status_code == 200
    for bad in (1, 0, -3, float("nan"), "5", 2.5, None):
        with pytest.raises(ValueError):
            constants.c4_exact(bad)


def test_g28_2():
    for n in (5000, 100000, 10 ** 7):
        v = constants.c4_exact(n)
        assert math.isfinite(v) and 0.0 < v < 1.0, n
    assert abs(constants.c4_exact(5000) - (1 - 1 / (4 * 5000) - 7 / (32 * 5000 ** 2))) < 1e-9
    # the direct gamma function is never called by the constants code (it overflows above n of about 340)
    for path in (APP / "spc").rglob("*.py"):
        if path.name in ("supporting.py",):                                          # Weibull MTTF uses gamma(1 + 1/beta): a small argument
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Call):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                assert name != "gamma", f"{path.name}:{node.lineno} calls {name}"
    with pytest.raises(OverflowError):
        math.gamma(400)                                                              # shows why the guard exists


def test_g28_3():
    for n in (2, 5, 25, 340, 1000, 1001, 10 ** 5, 10 ** 8, 10 ** 12, 10 ** 15, 10 ** 18):
        v = constants.c4_exact(n)
        assert v < 1.0 and v != 1.0 and v > 0.79, n
    xs = [constants.c4_exact(n) for n in (10, 100, 1000, 10 ** 4, 10 ** 6)]
    assert xs == sorted(xs)                                                          # still increasing with n


def test_g28_4():
    """A3, B3, B4 and sigma estimates all take c4 from constants; no second implementation of the log-gamma ratio exists."""
    forbidden = {"gammaln", "lgamma"}
    offenders = []
    for path in APP.rglob("*.py"):
        if path.name == "constants.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                offenders.append(f"{path.relative_to(APP)}:{node.lineno}")
            if isinstance(node, ast.alias) and node.name.split(".")[-1] in forbidden:
                offenders.append(f"{path.relative_to(APP)}:{node.lineno}")
            if isinstance(node, ast.FunctionDef) and node.name in ("c4", "c4_n", "_c4", "c4_exact", "c4_of"):
                if path.name != "subgroups.py":                                        # c4_n there is a one-line wrapper of constants.c4_exact
                    offenders.append(f"{path.relative_to(APP)}:{node.lineno} def {node.name}")
    assert offenders == [], offenders
    from app.spc import subgroups as sg
    assert sg.c4_n(7) == constants.c4_exact(7) and sg.c4_n(30) == constants.c4_exact(30)
    a3, b3, b4 = sg.a2_and_a3(10)[1], sg.b3_and_b4(10)[0], sg.b3_and_b4(10)[1]
    assert a3 == constants.A3(10) and b3 == constants.B3(10) and b4 == constants.B4(10)
    assert abs(constants.A3(10) - 3 / (constants.c4(10) * math.sqrt(10))) < 1e-15


def test_g28_5():
    with TestClient(app) as c:
        for url, params in (("/api/v1/constants/c4", {"n": 12}), ("/api/v1/constants/7", None), ("/api/v1/constants/c4", {"n": 100000})):
            r = c.get(url, params=params)
            assert r.status_code == 200 and r.json()["meta"]["constants_version"] == constants.CONSTANTS_VERSION, url
