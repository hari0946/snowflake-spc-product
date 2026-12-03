"""Quality gates for item [173] Response surface model."""
import itertools

import numpy as np

from app.spc.supporting import response_surface_model as rsm

GRID = np.array(list(itertools.product([-1.0, 0.0, 1.0], repeat=2)))


def _y(b0, b, B2):
    x1, x2 = GRID[:, 0], GRID[:, 1]
    return b0 + b[0] * x1 + b[1] * x2 + B2[0] * x1 ** 2 + B2[1] * x2 ** 2 + B2[2] * x1 * x2


def test_173_1():
    r = rsm([[-1], [0], [1]], [8, 10, 9])
    est = [c["estimate"] for c in r["coefficients"]]
    assert np.allclose(est, [10.0, 0.5, -1.5], atol=1e-4) and abs(r["stationary_point_coded"][0] - 0.1667) <= 1e-4
    assert abs(r["predicted_at_stationary"] - 10.0417) <= 1e-4 and r["nature"] == "maximum"


def test_173_2():
    x, y = np.array([-1.0, 0.0, 1.0]), np.array([8.0, 10.0, 9.0])
    D = np.c_[np.ones(3), x, x ** 2]
    beta = np.linalg.lstsq(D, y, rcond=None)[0]
    r = rsm([[-1], [0], [1]], y)
    assert np.allclose([c["estimate"] for c in r["coefficients"]], beta, atol=1e-9)
    B, b = np.array([[beta[2]]]), np.array([beta[1]])
    assert abs(r["stationary_point_coded"][0] - (-0.5 * np.linalg.solve(B, b))[0]) <= 1e-12


def test_173_3():
    cases = {"maximum": ([-2.0, -3.0, 0.5], "maximum"), "minimum": ([2.0, 3.0, 0.5], "minimum"), "saddle": ([2.0, -3.0, 0.5], "saddle")}
    for name, (B2, want) in cases.items():
        r = rsm(GRID, _y(5.0, [0.4, -0.3], B2))
        assert r["nature"] == want, name


def test_173_4():
    r = rsm([[-1], [0], [1]], [8, 10, 9], centre=[200.0], half_range=[50.0])
    assert abs(r["stationary_point_natural"][0] - (200 + 50 * r["stationary_point_coded"][0])) <= 1e-9


def test_173_5():
    b0, b, B2 = 7.0, [1.2, -0.6], [-2.0, -1.5, 0.4]
    r = rsm(GRID, _y(b0, b, B2))
    est = {c["term"]: c["estimate"] for c in r["coefficients"]}
    assert abs(est["intercept"] - b0) <= 1e-9 and abs(est["x1"] - b[0]) <= 1e-9 and abs(est["x2"] - b[1]) <= 1e-9
    assert abs(est["x1^2"] - B2[0]) <= 1e-9 and abs(est["x2^2"] - B2[1]) <= 1e-9 and abs(est["x1*x2"] - B2[2]) <= 1e-9
    Bm = np.array([[B2[0], B2[2] / 2], [B2[2] / 2, B2[1]]])
    xs = -0.5 * np.linalg.solve(Bm, np.array(b))
    assert np.allclose(r["stationary_point_coded"], xs, atol=1e-9) and abs(r["predicted_at_stationary"] - (b0 + 0.5 * xs @ np.array(b))) <= 1e-9
