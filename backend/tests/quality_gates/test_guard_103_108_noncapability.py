"""Guardrails items 103-108: percentile method, Box-Cox, Johnson, count-data capability, capability CIs, Taguchi loss. Names: test_g<item>_<k>."""
import math
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData, NonPositiveData, OptimiserFailed, PreconditionFailed
from app.main import app
from app.spc import capability as cap
from tests.fakes import FakeRepo
from tests.test_charts_api import Q

RNG = np.random.default_rng(31)
LN = list(RNG.lognormal(1.0, 0.4, 200))
CAPQ = {**Q, "to": "2027-12-31T00:00:00Z"}


def test_g103_1():
    with pytest.raises(InsufficientData) as e:
        cap.percentile_method_non_normal(LN, 1.0, 9.0, "empirical")
    assert e.value.extra["n_required"] == 1000 and e.value.status_code == 422
    assert cap.percentile_method_non_normal(list(RNG.lognormal(1, 0.4, 1200)), 1.0, 9.0, "empirical")["method"] == "empirical"


def test_g103_2():
    up = cap.percentile_method_non_normal(LN, None, 9.0)
    assert up["ppu"] is not None and up["ppl"] is None and up["pp"] is None
    lo = cap.percentile_method_non_normal(LN, 1.0, None)
    assert lo["ppl"] is not None and lo["ppu"] is None


def test_g103_3():
    heavy = [5.0] * 900 + list(RNG.normal(5, 0.001, 100)) + [6.0, 4.0]
    r = cap.percentile_method_non_normal(heavy, 3.0, 7.0, "empirical") if len(heavy) >= 1000 else None
    assert r is not None
    flat = [5.0] * 1100
    r = cap.percentile_method_non_normal(flat, 3.0, 7.0, "empirical")
    assert r["pp"] is None and r["ppu"] is None and r["ppl"] is None                          # q_high / q_low equal to the median: null


def test_g103_4():
    r = cap.percentile_method_non_normal(list(RNG.uniform(1, 2, 120)) + list(RNG.uniform(8, 9, 120)), 0.0, 12.0)    # bimodal: no candidate fits
    assert r["distribution"] in cap.NN_CANDIDATES and r["gof_p"] is not None and r["gof_p"] < 0.05 and "POOR_FIT" in r["warnings"]


def test_g103_5():
    from app.services import capability as svc
    import inspect
    assert "executor" in inspect.getsource(svc) and "run_heavy" in __import__("app.executor", fromlist=["x"]).__dict__


def test_g103_6():
    r = cap.percentile_method_non_normal(list(RNG.normal(10, 1, 40)), 5.0, 15.0)
    assert isinstance(r["extrapolated_quantiles"], list)
    far = cap.percentile_method_non_normal(list(RNG.normal(10, 1, 40)), 5.0, 15.0)
    assert "q_high" in far["extrapolated_quantiles"] or "q_low" in far["extrapolated_quantiles"]          # the 0.135 / 99.865 % quantiles lie beyond 40 readings


def test_g104_1(monkeypatch):
    with pytest.raises(NonPositiveData) as e:
        cap.box_cox_transformation([0.0] + LN)
    assert e.value.status_code == 422 and e.value.code == "NON_POSITIVE_DATA"
    r = cap.box_cox_transformation([0.0] + LN, shift=1.0)
    assert r["shift"] == 1.0                                                                    # a recorded shift is stored with the model
    fake = FakeRepo(monkeypatch, values=[0.0] + LN)
    with TestClient(app) as c:
        assert c.post("/api/v1/parameters/1/transform/box-cox/fit", params=CAPQ).status_code == 422
        assert c.post("/api/v1/parameters/1/transform/box-cox/fit", params={**CAPQ, "shift": 1.0}).json()["data"]["shift"] == 1.0


def test_g104_2():
    r = cap.box_cox_transformation(list(RNG.uniform(1, 1.0001, 100) ** 0.01 + np.arange(100) * 1e-12))
    assert isinstance(r["warnings"], list)
    x = np.exp(RNG.normal(0, 4.0, 200))                                                         # so wide that lambda runs to the boundary
    r = cap.box_cox_transformation(list(x ** 5))
    assert (abs(r["lambda_hat"]) >= 4.999) == ("TRANSFORMATION_NOT_ADEQUATE" in r["warnings"]) and r["adequate"] is (abs(r["lambda_hat"]) < 4.999)


def test_g104_3():
    with pytest.raises(InsufficientData):
        cap.box_cox_transformation(LN[:29])
    assert cap.box_cox_transformation(LN[:30])["n"] == 30


def test_g104_4():
    x = np.array([1.0, 2.0, 3.0])
    assert np.allclose(cap.box_cox(x, 1e-9), np.log(x), atol=1e-8)                              # lambda = 1e-9: expm1 form, no cancellation
    assert np.allclose(cap.box_cox(x, -5.0), (x ** -5.0 - 1.0) / -5.0, rtol=1e-12)
    tiny = cap.box_cox(np.array([1.0 + 1e-12]), 1e-9)
    assert tiny[0] == pytest.approx(1e-12, rel=1e-3)


def test_g104_5():
    y = cap.box_cox(np.array([2.0, 3.0]), 0.5)
    assert np.allclose(cap.box_cox_inverse(y, 0.5), [2.0, 3.0])
    bad = cap.box_cox_inverse_checked([-10.0, 1.0], 0.5)                                         # 0.5 y + 1 <= 0 for y = -10
    assert bad["values"][0] is None and bad["reason_code"] == "OUT_OF_VALID_RANGE" and bad["values"][1] is not None


def test_g104_6():
    with pytest.raises(OptimiserFailed) as e:
        cap._bc_mle(np.array(LN), max_seconds=0.0)
    assert e.value.status_code == 422 and e.value.extra["reason_code"] == "TIMEOUT" and cap.BC_MAX_ITERATIONS > 0


def test_g105_1():
    with pytest.raises(PreconditionFailed) as e:
        cap.johnson_transformation(list(RNG.uniform(1, 2, 120)) + list(RNG.uniform(8, 9, 120)))
    assert e.value.status_code == 409 and e.value.code == "NO_ADEQUATE_TRANSFORM"


def test_g105_2():
    r = cap.johnson_transformation(LN, 0.5, 20.0, 3.0)
    z = cap.johnson_transform([-1e9, 1e9], r["family"], r["gamma"], r["eta"], r["epsilon"], r["lambda"])
    assert np.isnan(z).any() or r["family"] == "SU"                                              # outside the support: not transformable (SL / SB give NaN)
    if r["family"] != "SU":
        assert np.isnan(cap.johnson_transform([r["epsilon"] - 1.0], r["family"], r["gamma"], r["eta"], r["epsilon"], r["lambda"])[0])


def test_g105_3():
    with pytest.raises(InsufficientData) as e:
        cap.johnson_transformation(LN[:49])
    assert e.value.extra["n_required"] == 50


def test_g105_4():
    from app.spc import capability
    with pytest.raises(PreconditionFailed):
        cap.johnson_transformation([5.0] * 60)                                                   # a constant series cannot be fitted: controlled error
    r = cap.johnson_transformation(LN)
    assert r["family"] in ("SU", "SL", "SB")


def test_g105_5():
    for eta, lam in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -2.0), (float("nan"), 1.0)):
        with pytest.raises(BadArgument):
            cap.johnson_transform([1.0, 2.0], "SU", 0.0, eta, 0.0, lam)
    with pytest.raises(BadArgument):
        cap.johnson_transform([1.0], "XX", 0.0, 1.0, 0.0, 1.0)


def test_g105_6():
    import inspect
    from app.services import capability as svc
    assert "executor.run_light(cap.johnson_transformation" in inspect.getsource(svc) or "run_auto" in inspect.getsource(svc)


def test_g106_1():
    r = cap.capability_for_count_data("binomial", [0, 0, 0], [100, 100, 100])
    assert r["p_bar"] == 0.0 and r["z"] is None and r["upper_bound_only"] is True and r["ci_upper"] > 0


def test_g106_2():
    r = cap.capability_for_count_data("binomial", [60, 55, 70], [100, 100, 100])
    assert r["p_bar"] > 0.5 and r["z"] <= 0 and r["z_non_positive"] is True


def test_g106_3(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[])
    from tests.fakes import inspections_frame
    fake.inspections = inspections_frame([1, 25, 0, 30, 2, 28, 0, 1, 27, 0, 26, 1, 0, 29, 1, 0, 24, 1, 0, 31], [100] * 20)
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability/attribute", params={**CAPQ, "model": "binomial"})
    assert r.status_code == 200 and "dispersion_ok" in str(r.json()["data"]) or "gates" in r.json()["data"]


def test_g106_4():
    for c, n in (([5], [3]), ([-1], [10]), ([2.5], [10]), ([2], [0])):
        with pytest.raises(ValueError):
            cap.capability_for_count_data("binomial", c, n)


def test_g106_5(monkeypatch):
    from tests.fakes import inspections_frame
    fake = FakeRepo(monkeypatch, values=[])
    fake.inspections = inspections_frame([5, 4, 6, 5, 40, 5, 4, 6], [100] * 8)                   # a sample far beyond the 3-sigma limits
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability/attribute", params={**CAPQ, "model": "binomial"}).json()["data"]
    assert d["gates"]["stable"] is False if "stable" in d["gates"] else d["gates"]["stability_ok"] is False


def test_g106_6():
    for c in ([0], [10]):
        r = cap.capability_for_count_data("binomial", c, [10])
        assert math.isfinite(r["ci_lower"]) and math.isfinite(r["ci_upper"])                      # k = 0 and k = N: no beta-quantile error


def test_g107_1():
    r = cap.capability_confidence_intervals(1.5, "cp", 20, 19.0)
    assert r["low_n"] is True and r["lower"] is not None
    assert cap.capability_confidence_intervals(1.5, "cp", 60, 59.0)["low_n"] is False


def test_g107_2():
    r = cap.capability_confidence_intervals(0.1, "cpk", 10, 9.0)
    assert r["lower"] < 0                                                                       # a negative lower bound is allowed


def test_g107_3(monkeypatch):
    skew = list(np.exp(RNG.normal(0, 0.8, 80)) + 7.0)
    fake = FakeRepo(monkeypatch, values=skew)
    fake.parameter_overrides = {"LSL": 5.0, "USL": 25.0}
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert d["expected"]["normality_ok"] is False and d["gates"]["gates_passed"] is False        # the normal-theory interval comes with the gate that says it is invalid


def test_g107_4():
    assert cap.capability_confidence_intervals(1.5, "cp", 60, 12.5)["lower"] > 0                 # a non-integer nu is accepted
    for nu in (0, -3.0):
        with pytest.raises(InsufficientData) as e:
            cap.capability_confidence_intervals(1.5, "cp", 60, nu)
        assert e.value.status_code == 422


def test_g107_5():
    for conf in (0.0, 1.0, -0.5, 95, float("nan")):
        with pytest.raises(BadArgument):
            cap.capability_confidence_intervals(1.5, "cp", 60, 59.0, conf)


def test_g107_6(monkeypatch):
    from scipy import stats
    monkeypatch.setattr(stats.chi2, "ppf", lambda *a, **k: float("nan"))
    r = cap.capability_confidence_intervals(1.5, "cp", 60, 59.0)
    assert r["lower"] is None and r["upper"] is None and r["reason_code"] == "QUANTILE_UNDEFINED"


def test_g108_1(monkeypatch):
    with pytest.raises(PreconditionFailed) as e:
        cap.taguchi_loss_function(None, 8.0, 12.0, 5.0, 5.0)
    assert e.value.code == "TARGET_REQUIRED" and e.value.status_code == 409
    with pytest.raises(PreconditionFailed) as e:
        cap.taguchi_loss_function(10.0, 8.0, 12.0, None, 5.0)
    assert e.value.code == "COST_REQUIRED" and e.value.status_code == 409
    fake = FakeRepo(monkeypatch, values=[10.0 + i * 0.01 for i in range(40)])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": None}
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/taguchi-loss", params={**CAPQ, "cost_at_lsl": 5, "cost_at_usl": 5})
    assert r.status_code == 409 and r.json()["code"] == "TARGET_REQUIRED"


def test_g108_2():
    for lsl, usl in ((10.0, 12.0), (8.0, 10.0)):
        with pytest.raises(BadArgument) as e:
            cap.taguchi_loss_function(10.0, lsl, usl, 5.0, 5.0)
        assert e.value.status_code == 400


def test_g108_3():
    for cost in (-1.0, float("nan"), float("inf"), "x", True):
        with pytest.raises(BadArgument):
            cap.taguchi_loss_function(10.0, 8.0, 12.0, cost, 5.0)


def test_g108_4(monkeypatch):
    r = cap.taguchi_loss_function(10.0, 8.0, 12.0, 4.0, 4.0, values=[10.0, 11.0, 9.0])
    assert r["label"] == "model, not booked cost"
    fake = FakeRepo(monkeypatch, values=[10.0 + i * 0.01 for i in range(40)])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/taguchi-loss", params={**CAPQ, "cost_at_lsl": 5, "cost_at_usl": 5}).json()["data"]
    assert d["label"] == "model, not booked cost"
