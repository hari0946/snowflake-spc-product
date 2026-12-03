"""Guardrails items 169-174: MTBF/availability, OEE, COPQ, factorial effects, response surface, Taguchi S/N. Names: test_g<item>_<k>."""
import itertools
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData
from app.main import app
from app.spc import supporting as sp
from tests.fakes import FakeRepo

RNG = np.random.default_rng(169)
WIN = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"}


def post(path, body=None, raw=None):
    with TestClient(app) as c:
        if raw is not None:
            return c.post("/api/v1" + path, content=raw, headers={"content-type": "application/json"})
        return c.post("/api/v1" + path, json=body)


def reliability(events, window=WIN):
    f = FakeRepo.__new__(FakeRepo)
    with TestClient(app) as c:
        return c.get("/api/v1/assets/M1/reliability", params=window)


# ---------------------------------------------------------------- 169 MTBF / availability
def test_g169_1(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.events = []
    d = reliability(None).json()["data"]
    assert d["mtbf_h"] is None and d["mtbf_lower_95_h"] == pytest.approx(96 / -math.log(0.05)) and d["failure_rate_per_h"] is None
    r = sp.mtbf_and_availability(0.0, 0, 0.0)
    assert r["mtbf_h"] is None and r["mtbf_lower_95_h"] is None


def test_g169_2(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.events = [[1, "M1", "BREAKDOWN", "2026-01-02 12:00:00", "2026-01-02 10:00:00", None]]
    r = reliability(None)
    assert r.status_code == 400 and "before" in r.json()["detail"]
    f.events = [[1, "M1", "BREAKDOWN", "2026-01-02 10:00:00", "2026-01-02 10:00:00", None]]
    assert reliability(None).status_code in (200, 400)
    with pytest.raises(ValueError):
        sp.mtbf_and_availability(-5.0, 1, 1.0)


def test_g169_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.events = [[1, "M1", "BREAKDOWN", "2026-01-02 10:00:00", "2026-01-02 12:00:00", None], [2, "M1", "BREAKDOWN", "2026-01-02 10:00:00", "2026-01-02 12:00:00", None],
                [3, "M1", "BREAKDOWN", "2026-01-02 11:00:00", "2026-01-02 13:00:00", None], [4, "M1", "BREAKDOWN", "2026-01-03 10:00:00", "2026-01-03 11:00:00", None]]
    d = reliability(None).json()["data"]
    assert d["failures"] == 2 and d["n_events"] == 4 and d["n_merged"] == 2 and d["unplanned_down_h"] == pytest.approx(4.0)


def test_g169_4(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    for w in ({"from": "2026-01-05T00:00:00Z", "to": "2026-01-01T00:00:00Z"}, {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T00:00:00Z"}):
        assert reliability(None, w).status_code == 400


def test_g169_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.events = [[1, "M1", "PLANNED_STOP", "2026-01-02 00:00:00", "2026-01-02 08:00:00", None], [2, "M1", "BREAKDOWN", "2026-01-03 10:00:00", "2026-01-03 12:00:00", None]]
    d = reliability(None).json()["data"]
    assert d["planned_down_h"] == 8 and d["operating_h"] == pytest.approx(96 - 8 - 2)
    f.events = [[1, "M1", None, "2026-01-02 00:00:00", "2026-01-02 08:00:00", None]]
    r = reliability(None)
    assert r.status_code == 400 and "type" in r.json()["detail"]
    f.events = [[1, "M1", "  ", "2026-01-02 00:00:00", "2026-01-02 08:00:00", None]]
    assert reliability(None).status_code == 400


# ---------------------------------------------------------------- 170 OEE
def oee(rows):
    return post("/calculators/oee", {"rows": rows})


def row(**kw):
    return {"planned_min": 480, "run_min": 400, "total_count": 800, "good_count": 780, "ideal_cycle_min": 0.4, **kw}


def test_g170_1():
    assert oee([row(planned_min=0)]).status_code == 422
    d = oee([row(total_count=0, good_count=0)]).json()["data"]
    assert d["rows"][0]["quality"] is None and d["rows"][0]["oee"] == 0.0


def test_g170_2():
    assert oee([row(good_count=900)]).status_code == 400
    for k in ("planned_min", "run_min", "total_count", "good_count", "ideal_cycle_min"):
        assert oee([row(**{k: -1})]).status_code in (400,), k
    assert oee([row(planned_min=-480)]).status_code == 400


def test_g170_3():
    assert oee([row(run_min=500)]).status_code == 400


def test_g170_4():
    w1 = {"count_from": "2026-01-01T06:00:00Z", "count_to": "2026-01-01T14:00:00Z"}
    ok = oee([row(**w1, stops_from="2026-01-01T06:00:00Z", stops_to="2026-01-01T14:00:00Z")])
    assert ok.status_code == 200
    bad = oee([row(**w1, stops_from="2026-01-01T07:00:00Z", stops_to="2026-01-01T15:00:00Z")])
    assert bad.status_code == 400 and "boundar" in bad.json()["detail"]


def test_g170_5():
    for ideal in (0, None):
        r = oee([row(ideal_cycle_min=ideal)])
        assert r.status_code == 409 and r.json()["code"] == "CYCLE_TIME_REQUIRED"
    assert oee([{k: v for k, v in row().items() if k != "ideal_cycle_min"}]).status_code == 409


# ---------------------------------------------------------------- 171 COPQ
def copq(entries, sales=None):
    return post("/calculators/copq", {"entries": entries, **({"sales": sales} if sales else {})})


def ent(**kw):
    return {"period": "2026-01", "category": "internal_failure", "amount": 100.0, "currency": "USD", **kw}


def test_g171_1():
    r = copq([ent(), ent(currency="EUR", category="external_failure")])
    assert r.status_code == 409 and r.json()["code"] == "MIXED_CURRENCIES"


def test_g171_2():
    d = copq([ent(amount=500.0), ent(amount=-120.0)]).json()["data"]
    assert d["rows"][0]["internal_failure"] == 380.0


def test_g171_3():
    d = copq([ent()]).json()["data"]
    assert set(d["rows"][0]["not_recorded"]) == {"prevention", "appraisal", "external_failure"} and d["rows"][0]["prevention"] == 0.0


def test_g171_4():
    for sales in (None, {"2026-01": 0}, {"2025-12": 1000}):
        d = copq([ent()], sales).json()["data"]
        assert d["rows"][0]["copq_pct_sales"] is None
    assert copq([ent()], {"2026-01": 1000}).json()["data"]["rows"][0]["copq_pct_sales"] == pytest.approx(10.0)


def test_g171_5():
    for tok in ("NaN", "Infinity", "-Infinity"):
        assert post("/calculators/copq", raw='{"entries": [{"period": "2026-01", "category": "internal_failure", "amount": %s, "currency": "USD"}]}' % tok).status_code == 400
    assert copq([ent(amount=1e15)]).status_code == 400
    assert copq([ent(amount=-1e15)]).status_code == 400
    assert copq([ent(amount=1e6)]).status_code == 200


# ---------------------------------------------------------------- 172 factorial
L2 = [list(r) for r in itertools.product((-1, 1), repeat=2)]
L3 = [list(r) for r in itertools.product((-1, 1), repeat=3)]


def effects(levels, responses, **kw):
    return post("/doe/effects", {"levels": levels, "responses": responses, **kw})


def test_g172_1():
    r = effects(L3[:-1], [[10.0, 11.0]] * 7)
    assert r.status_code == 422
    with pytest.raises(InsufficientData):
        sp.factorial_effects(L3[:-1] + [L3[0]], [[1.0]] * 8)


def test_g172_2():
    d = effects(L2, [[10.0], [14.0], [11.0], [19.0]]).json()["data"]
    assert all(e["method"] == "lenth" for e in d["effects"]) and "Lenth" in d["note"] and all(e["p_value"] is None for e in d["effects"])


def test_g172_3():
    d = effects(L2, [[10.0, 10.2], [14.0, 14.1], [11.0, 10.9], [19.0, 19.2]], centre=[14.0, 14.2, 13.9]).json()["data"]
    assert d["curvature"]["n_centre"] == 3 and d["curvature"]["curvature"] is not None


def test_g172_4():
    L = [[-1, -1, -1], [1, -1, 1], [-1, 1, 1], [1, 1, -1]]                       # 2^(3-1), C = AB
    y = [[10.0, 10.1], [14.0, 14.2], [11.0, 11.1], [19.0, 19.1]]
    d = effects(L, y).json()["data"]
    assert d["aliases"] and any({"AB", "C"} <= set(g) for g in d["aliases"].values()) or any("C" in a for a in d["aliases"].values())
    labels = [e["term"] for e in d["effects"]]
    assert len(labels) == 3 and d["design"] == "fractional"
    full = effects(L3, [[1.0, 1.1]] * 8)
    assert full.json()["data"]["design"] == "full"


def test_g172_5():
    assert effects([[-1], [0], [1]], [[1.0]] * 3).status_code == 400
    assert effects([[-1, -1], [1, -1], [-1, 1], [1, 1]], [[1.0]] * 4, names=["A", "A"]).status_code == 400
    for bad in ("A;DROP", "<b>", "x" * 40, "", "1A", "A B"):
        assert effects(L2, [[1.0, 1.2]] * 4, names=[bad, "B"]).status_code == 400, bad
    assert effects(L2, [[1.0, 1.2], [3.0, 3.1], [2.0, 2.2], [5.0, 5.1]], names=["Temp", "Press_2"]).status_code == 200


def test_g172_6():
    d = effects(L2, [[10.0, 10.2, float("nan")], [14.0, 14.1, 14.0], [11.0, 10.9, 11.1], [19.0, 19.2, float("inf")]]) if False else None
    body = '{"levels": [[-1,-1],[1,-1],[-1,1],[1,1]], "responses": [[10.0, 10.2, NaN], [14.0, 14.1, 14.0], [11.0, 10.9, 11.1], [19.0, 19.2, Infinity]]}'
    r = post("/doe/effects", raw=body)
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    with pytest.raises(ValueError):
        sp.factorial_effects(L2, [[1.0, float("nan")]] * 4)


# ---------------------------------------------------------------- 173 response surface
def rsm(x, y, **kw):
    return post("/doe/rsm", {"x": x, "y": y, **kw})


CCD = [[-1, -1], [1, -1], [-1, 1], [1, 1], [-1.414, 0], [1.414, 0], [0, -1.414], [0, 1.414], [0, 0], [0, 0], [0, 0]]


def test_g173_1():
    assert rsm([[-1, -1], [1, -1], [-1, 1], [1, 1]], [1.0, 2.0, 3.0, 5.0]).status_code == 422


def test_g173_2():
    x = [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
    y = [3 + 2 * a + b for a, b in x]                                    # no curvature: B = 0
    d = rsm(x, y).json()["data"]
    assert d["stationary_point_coded"] is None and d["steepest_ascent"] is not None and "steepest" in d["note"]


def test_g173_3():
    x = [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)][:6]
    d = rsm(x, [1.0, 3.0, 2.0, 4.0, 6.0, 5.0]).json()["data"]
    assert d["saturated"] is True and all(c["std_error"] is None for c in d["coefficients"]) and d["adj_r_squared"] is None


def test_g173_4():
    y = [5 - (a - 3) ** 2 - (b - 3) ** 2 + RNG.normal(0, 0.01) for a, b in CCD]
    d = rsm(CCD, y).json()["data"]
    assert d["nature"] == "maximum" and d["inside_region"] is False and d["extrapolation"] is True
    inside = [5 - (a - 0.2) ** 2 - (b + 0.1) ** 2 + RNG.normal(0, 0.01) for a, b in CCD]
    d2 = rsm(CCD, inside).json()["data"]
    assert d2["inside_region"] is True and d2["extrapolation"] is False


def test_g173_5():
    y = [5 - a ** 2 - b ** 2 for a, b in CCD]
    assert rsm(CCD, y, centre=[10.0, 20.0], half_range=[0.0, 5.0]).status_code == 400
    assert rsm(CCD, y, centre=[10.0, 20.0], half_range=[2.0, -5.0]).status_code == 400
    assert rsm(CCD, y, centre=[10.0, 20.0], half_range=[2.0, 5.0]).status_code == 200


def test_g173_6():
    import inspect
    src = inspect.getsource(sp.response_surface_model)
    assert "pinv(D.T @ D)" not in src and "inv(D.T" not in src and "lstsq" in src
    y = [5 - a ** 2 - b ** 2 for a, b in CCD]
    assert sp.response_surface_model(CCD, [v + RNG.normal(0, 0.05) for v in y])["coefficients"][1]["std_error"] > 0


# ---------------------------------------------------------------- 174 Taguchi
def sn(responses, kind, **kw):
    return post("/doe/signal-to-noise", {"levels": [[-1], [1]], "responses": responses, "type": kind, **kw})


def test_g174_1():
    d = sn([[10.0, 0.0, 12.0], [20.0, 22.0, 21.0]], "larger").json()["data"]
    assert d["runs"][0]["sn_db"] is None and d["runs"][0]["reason_code"] == "ZERO_RESPONSE"


def test_g174_2():
    d = sn([[0.0, 0.0, 0.0], [1.0, 2.0, 1.5]], "smaller").json()["data"]
    assert d["runs"][0]["sn_db"] is None and d["runs"][0]["reason_code"] == "PERFECT_RESULT"


def test_g174_3():
    d = sn([[5.0, 5.0, 5.0], [1.0, 2.0, 1.5]], "nominal").json()["data"]
    assert d["runs"][0]["sn_db"] is None and d["runs"][0]["reason_code"] == "ZERO_VARIANCE" and "no variation observed" in d["runs"][0]["note"]


def test_g174_4():
    assert sn([[10.0, -2.0, 12.0], [20.0, 22.0, 21.0]], "larger").status_code == 400
    with pytest.raises(BadArgument):
        sp.taguchi_signal_to_noise_ratio([1.0, -1.0], "larger")


def test_g174_5():
    assert sn([[5.0], [1.0, 2.0]], "nominal").status_code == 422
    with pytest.raises(InsufficientData):
        sp.taguchi_signal_to_noise_ratio([5.0], "nominal")


def test_g174_6():
    body = '{"levels": [[-1],[1]], "responses": [[10.0, NaN, 12.0, 11.0], [20.0, 22.0, Infinity, 21.0]], "type": "larger"}'
    r = post("/doe/signal-to-noise", raw=body)
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["runs"][0]["n"] == 3
    with pytest.raises(ValueError):
        sp.taguchi_signal_to_noise_ratio([1.0, float("nan")], "larger")
    body2 = '{"levels": [[-1],[1]], "responses": [[NaN, NaN], [20.0, 22.0]], "type": "larger"}'
    assert post("/doe/signal-to-noise", raw=body2).status_code == 422
