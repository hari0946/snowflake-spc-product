"""Guardrails items 164-168: OC curve, AOQ/AOQL/ATI, variables plan, SPRT, Weibull. Names: test_g<item>_<k>."""
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData, OptimiserFailed
from app.main import app
from app.spc import supporting as sp
from tests.fakes import FakeRepo, inspections_frame

RNG = np.random.default_rng(164)


def post(path, body=None, raw=None, headers=None):
    with TestClient(app) as c:
        if raw is not None:
            return c.post("/api/v1" + path, content=raw, headers={"content-type": "application/json"})
        return c.post("/api/v1" + path, json=body, headers=headers)


# ---------------------------------------------------------------- 164 OC curve
def test_g164_1():
    assert post("/sampling/oc-curve", {"n": 10, "c": 10}).status_code == 400
    assert post("/sampling/oc-curve", {"n": 10, "c": 12}).status_code == 400
    assert post("/sampling/oc-curve", {"n": 60, "c": 1, "lot_size": 50}).status_code == 400
    for pm in (0, -0.1, 1.5):
        assert post("/sampling/oc-curve", {"n": 10, "c": 1, "p_max": pm}).status_code == 400
    with pytest.raises(BadArgument):
        sp.oc_curve(10, 10)


def test_g164_2():
    for body in ({"n": 10.5, "c": 1}, {"n": 10, "c": 1.5}, {"n": 10, "c": 1, "lot_size": 100.5}):
        assert post("/sampling/oc-curve", body).status_code == 400
    with pytest.raises(BadArgument):
        sp.oc_curve(10.5, 1)


def test_g164_3():
    r = post("/sampling/oc-curve", {"n": 20, "c": 0}).json()["data"]
    assert "inflection" in r["note"]
    assert post("/sampling/oc-curve", {"n": 20, "c": 1}).json()["data"]["note"] is None


def test_g164_4():
    assert len(post("/sampling/oc-curve", {"n": 20, "c": 1, "points": 2000}).json()["data"]["curve"]) == 2000
    assert post("/sampling/oc-curve", {"n": 20, "c": 1, "points": 2001}).status_code == 400
    with pytest.raises(BadArgument):
        sp.oc_curve(20, 1, points=100000)


def test_g164_5():
    for tok in ("NaN", "Infinity"):
        assert post("/sampling/oc-curve", raw='{"n": 10, "c": 1, "p_max": %s}' % tok).status_code == 400
    with pytest.raises(BadArgument):
        sp.oc_curve(10, 1, p_max=float("nan"))
    assert sp.oc_curve(10, 1) == sp.oc_curve(10, 1)


# ---------------------------------------------------------------- 165 AOQ
def test_g165_1():
    r = post("/sampling/aoq", {"lot_size": 50, "n": 50, "c": 2}).json()["data"]
    assert r["aoql"] == 0.0 and all(pt["aoq"] == 0.0 for pt in r["curve"])
    assert post("/sampling/aoq", {"lot_size": 50, "n": 51, "c": 2}).status_code == 400


def test_g165_2():
    r = post("/sampling/aoq", {"lot_size": 1000, "n": 80, "c": 2, "rectifying": False})
    assert r.status_code == 400 and "rectifying" in r.json()["detail"]
    assert post("/sampling/aoq", {"lot_size": 1000, "n": 80, "c": 2}).status_code == 200


def test_g165_3(monkeypatch):
    from scipy import optimize

    def boom(*a, **k):
        raise RuntimeError("optimiser failed")
    monkeypatch.setattr(optimize, "minimize_scalar", boom)
    r = sp.aoq_aoql_ati(1000, 80, 2)
    assert r["aoql_method"] == "grid" and math.isfinite(r["aoql"]) and 0 < r["aoql"] < 0.1 and math.isfinite(r["p_at_aoql"])
    monkeypatch.undo()
    assert sp.aoq_aoql_ati(1000, 80, 2)["aoql_method"] == "optimiser"


def test_g165_4():
    for body in ({"lot_size": 1000, "n": 80, "c": 2, "p": 1.5}, {"lot_size": 1000, "n": 80, "c": 2, "p": -0.1}, {"lot_size": 1, "n": 1, "c": 0},
                 {"lot_size": 1000, "n": 0, "c": 0}, {"lot_size": 1000.5, "n": 80, "c": 2}, {"lot_size": 1000, "n": 80.5, "c": 2}):
        assert post("/sampling/aoq", body).status_code == 400, body
    with pytest.raises(BadArgument):
        sp.aoq_aoql_ati(1000.5, 80, 2)


def test_g165_5():
    r = post("/sampling/aoq", {"lot_size": 1000, "n": 80, "c": 2}).json()["data"]
    assert "inspection error" in r["note"] and "ignored" in r["note"]


# ---------------------------------------------------------------- 166 variables plan
def decide(body):
    return post("/sampling/variables/decide", body)


def test_g166_1():
    r = decide({"values": [10.0] * 8, "k": 1.5, "lsl": 9.0, "usl": 11.0}).json()["data"]
    assert r["decision"] == "accept" and "ZERO_STANDARD_DEVIATION" in r["warnings"]
    out = sp.variables_sampling_plan([10.0] * 8, 1.5, 9.0, 11.0)
    assert out["decision"] == "accept"
    assert sp.variables_sampling_plan([12.0] * 8, 1.5, 9.0, 11.0)["decision"] == "reject"


def test_g166_2():
    r = decide({"values": list(RNG.lognormal(0, 1.2, 40)), "k": 1.0, "usl": 100.0}).json()["data"]
    assert "NON_NORMAL_SAMPLE_USE_AN_ATTRIBUTE_PLAN" in r["warnings"]


def test_g166_3():
    assert decide({"values": list(RNG.normal(10, 1, 10)), "k": 1.5, "usl": 15.0, "n": 12}).status_code == 400
    assert decide({"values": list(RNG.normal(10, 1, 10)), "k": 1.5, "usl": 15.0, "n": 10}).status_code == 200
    r = decide({"values": list(RNG.normal(10, 1, 10)), "aql": "1.0", "code_letter": "F", "usl": 15.0})
    assert r.status_code == 400 and "not in the plan table" in r.json()["detail"]
    assert decide({"values": list(RNG.normal(10, 1, 10)), "aql": "1.0", "usl": 15.0}).status_code == 400
    assert decide({"values": list(RNG.normal(10, 1, 10)), "usl": 15.0}).status_code == 400                 # neither k nor a stored plan


def test_g166_4():
    v = list(RNG.normal(10, 1, 10))
    r = decide({"values": v, "k": 1.5, "usl": 15.0, "side": "both"})
    assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED"
    assert decide({"values": v, "k": 1.5, "usl": 15.0, "side": "lower"}).status_code == 409
    assert decide({"values": v, "k": 1.5, "usl": 15.0, "side": "upper"}).status_code == 200
    assert decide({"values": v, "k": 1.5}).status_code == 409


def test_g166_5():
    with pytest.raises(TypeError):
        sp.VARIABLES_PLAN_TABLE["1.0"] = {}
    assert sp.VARIABLES_PLAN_TABLE_VERSION
    with pytest.raises(ValueError):
        sp.validate_variables_plan_table({"1.0": {"F": {"n": 1, "k": 1.0}}})
    sp.validate_variables_plan_table({"1.0": {"F": {"n": 10, "k": 1.4}}})


def test_g166_6():
    v = list(RNG.normal(10, 1, 10))
    vals = ", ".join(repr(float(x)) for x in v[:5]) + ", NaN, Infinity, " + ", ".join(repr(float(x)) for x in v[5:])
    r = post("/sampling/variables/decide", raw='{"values": [%s], "k": 1.5, "usl": 15.0}' % vals)
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 10


# ---------------------------------------------------------------- 167 SPRT
def design(**kw):
    return {"p0": 0.01, "p1": 0.05, "alpha": 0.05, "beta": 0.1, **kw}


def test_g167_1():
    for body in (design(p0=0.05, p1=0.05), design(p0=0.06, p1=0.05), design(alpha=0), design(alpha=0.5), design(beta=1.2), design(p0=0), design(p1=1)):
        assert post("/sampling/sprt/design", body).status_code == 400, body
    assert post("/sampling/sprt/design", design()).status_code == 200


def test_g167_2():
    d = sp.sequential_sampling_sprt(0.01, 0.05, 0.05, 0.1)
    r = sp.sprt_evaluate(d, [1] * 10 + [0] * 5)
    assert r["state"] == "reject" and r["ignored_after_decision"] == 15 - r["decided_at_item"] and r["ignored_after_decision"] > 0
    out = post("/sampling/sprt/evaluate", {"design": design(), "results": [1] * 10 + [0] * 5}).json()["data"]
    assert out["ignored_after_decision"] > 0


def test_g167_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    df = inspections_frame([0, 0, 1, 0], [1, 1, 1, 1], step_minutes=0)                  # all at the same instant: ties by INSPECTION_ID
    df = df.iloc[::-1].reset_index(drop=True)                                           # delivered in the wrong order
    f.inspections = df
    body = {"design": design(), "param_id": 1, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}}
    r = post("/sampling/sprt/evaluate", body)
    assert r.status_code == 200 and r.json()["data"]["source"] == "inspections" and "INSPECTION_ID" in r.json()["data"]["ordered_by"]
    assert r.json()["data"]["path"][2]["d"] == 1 and r.json()["data"]["path"][1]["d"] == 0          # the defective is the 3rd item (ID order), not the 2nd
    f.inspections = inspections_frame([0, 2], [5, 5])
    assert post("/sampling/sprt/evaluate", body).status_code == 400
    assert post("/sampling/sprt/evaluate", {"design": design(), "results": [0], "param_id": 1}).status_code == 400


def test_g167_4(monkeypatch):
    base = post("/sampling/sprt/design", design()).json()["data"]
    assert base["m_max"] == math.ceil(3 * base["n_fixed"]) and base["truncation_source"] == "config"
    assert post("/sampling/sprt/design", design(truncation=50)).json()["data"]["m_max"] == 50
    for t in (0, -5, 2.5):
        assert post("/sampling/sprt/design", design(truncation=t)).status_code == 400
    with pytest.raises(BadArgument):
        sp.sequential_sampling_sprt(0.01, 0.05, 0.05, 0.1, truncation=0)


def test_g167_5():
    for bad in ([0, 2], [0, -1], [0.5, 1], [0, "x"]):
        with pytest.raises((BadArgument, ValueError)):
            sp.sprt_evaluate(sp.sequential_sampling_sprt(0.01, 0.05, 0.05, 0.1), bad)
    assert post("/sampling/sprt/evaluate", {"design": design(), "results": [0, 1, 2]}).status_code == 400


# ---------------------------------------------------------------- 168 Weibull
F5 = [105.0, 160.0, 210.0, 255.0, 310.0, 390.0]


def test_g168_1():
    for body in ({"beta": 0, "eta": 100, "t": 10}, {"beta": -1, "eta": 100, "t": 10}, {"beta": 2, "eta": 0, "t": 10}, {"beta": 2, "eta": -5, "t": 10}):
        assert post("/reliability/weibull/evaluate", body).status_code == 400
    assert post("/reliability/weibull/fit", {"failures": [10, 20, 30, 40]}).status_code == 422
    assert post("/reliability/weibull/fit", {"failures": [], "suspensions": [100.0] * 10}).status_code == 422
    assert post("/reliability/weibull/fit", {"observations": [{"time": 100, "status": "suspended"}] * 10}).status_code == 422


def test_g168_2():
    r = post("/reliability/weibull/evaluate", {"beta": 0.5, "eta": 100, "t": 0}).json()["data"]
    assert r["hazard"] is None and "infinite" in r["note"]


def test_g168_3():
    for bad in ([0.0, 10, 20, 30, 40], [-5.0, 10, 20, 30, 40]):
        assert post("/reliability/weibull/fit", {"failures": bad}).status_code == 400
    assert post("/reliability/weibull/fit", {"failures": F5, "suspensions": [0.0]}).status_code == 400
    obs = [{"time": t, "status": "failed"} for t in F5] + [{"time": 400.0, "status": "suspended"}]
    assert post("/reliability/weibull/fit", {"observations": obs}).status_code == 200
    assert post("/reliability/weibull/fit", {"observations": [{"time": 5.0}, {"time": 6.0, "status": "failed"}]}).status_code == 400            # no status flag
    assert post("/reliability/weibull/fit", {"observations": [{"time": 5.0, "status": "maybe"}]}).status_code == 400
    assert post("/reliability/weibull/fit", {"failures": F5, "observations": obs}).status_code == 400
    assert post("/reliability/weibull/fit", {}).status_code == 400


def test_g168_4(monkeypatch):
    from scipy import optimize

    def boom(*a, **k):
        raise ValueError("f(a) and f(b) must have different signs")
    monkeypatch.setattr(optimize, "brentq", boom)
    with pytest.raises(OptimiserFailed) as e:
        sp.weibull_reliability(F5)
    assert e.value.status_code == 422 and e.value.extra["reason_code"] == "NO_CONVERGENCE"
    monkeypatch.undo()
    r = post("/reliability/weibull/fit", {"failures": [50.0] * 6})                       # identical failure times: the search cannot converge (runs in the pool)
    assert r.status_code == 422 and r.json()["code"] == "OPTIMISER_FAILED" and r.json()["reason_code"] == "NO_CONVERGENCE"
    with pytest.raises(OptimiserFailed) as e2:
        sp.weibull_reliability(F5, max_seconds=-1.0)
    assert e2.value.extra["reason_code"] == "TIMEOUT"
    with pytest.raises(OptimiserFailed):
        sp.weibull_reliability([50.0] * 6)                                                         # identical times: degenerate
    import inspect
    from app.services import supporting as svc
    assert "run_auto" in inspect.getsource(svc.weibull_fit) and "heavy=True" in inspect.getsource(svc.weibull_fit)


def test_g168_5():
    good = sp.weibull_reliability(list(210 * RNG.weibull(2.5, 30)))
    assert good["mixed_modes_suspected"] is False and good["plot_r2"] > 0.95
    mixed = sp.weibull_reliability(list(20 * RNG.weibull(8, 15)) + list(500 * RNG.weibull(8, 15)))
    assert mixed["mixed_modes_suspected"] is True and "separately" in mixed["advice"]


def test_g168_6():
    e = post("/reliability/weibull/evaluate", {"beta": 2, "eta": 100, "t": 50}).json()["data"]
    assert "MTBF" in e["mttf_note"] and "renewal" in e["mttf_note"]
    f = post("/reliability/weibull/fit", {"failures": F5}).json()["data"]
    assert "renewal" in f["mttf_note"]
