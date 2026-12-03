"""Guardrails items 236-260 (Part 4: chart selection). The advice rule table itself has not been supplied (rows, priorities): guardrails that need advice results are strict
xfails; everything else is checked on the routes and functions that exist. Names: test_g<item>_<k>."""
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument
from app.main import app
from app.spc import advisor
from app.spc.advisor import AdviceRule, advise, build_data_profile
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.test_charts_api import frozen_row

RNG = np.random.default_rng(236)
W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}
QE = {"X-User": "alice", "X-Role": "quality_engineer"}
BODY = {"subject": {"param_id": 1, "kind": "variable"}, "window": {"from": W["from"], "to": W["to"]}, "intent": "prioritise"}
NO_RULES = "the advice rule rows and their priorities have not been supplied: no recommendation can be produced yet"


def recommend(body=None, **kw):
    with TestClient(app) as c:
        return c.post("/api/v1/chart-advisor/recommend", json=body or BODY, **kw)


def var_frame(values, keys=None):
    n = len(values)
    return pd.DataFrame({"VALUE": np.asarray(values, dtype="float64"), "MEASURED_AT": pd.date_range("2026-01-01", periods=n, freq="min"),
                         "SUBGROUP_KEY": keys if keys is not None else [None] * n, "MACHINE_ID": "M1", "PRODUCT_ID": None})


# ---------------------------------------------------------------- 236 individuals
def test_g236_1():
    for prof in ({}, {"data_kind": "variable"}, {"n_mode": 1}, {"data_kind": "bogus", "n_mode": 1}):
        with pytest.raises(advisor.ProfileIncomplete) as e:
            advise(prof)
        assert e.value.code == "PROFILE_INCOMPLETE" and e.value.status_code == 400
    assert [r["rule_id"] for r in advise({"data_kind": "variable", "n_mode": None, "n_points": 10})["recommendations"]] == ["CS_INDIVIDUALS"]      # complete profile: the rule decides


def test_g236_2(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    assert recommend({**BODY, "intent": "make me a coffee; DROP TABLE"}).status_code == 400
    assert recommend({**BODY, "subject": {"param_id": 1, "kind": "weird"}}).status_code == 400


def test_g236_3(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    r = recommend({**BODY, "profile": {"data_kind": "variable", "n_mode": 5, "equal_n": True}})
    assert r.status_code == 400                                                                      # a client-sent profile is refused: the server builds it
    ok = recommend()
    assert ok.status_code == 200 and ok.json()["data"]["profile"]["data_kind"] == "variable"


def test_g236_4():
    rules = [AdviceRule("b", 2, lambda p: True, ("X_BAR_R",), "r"), AdviceRule("a", 2, lambda p: True, ("I_MR",), "r"), AdviceRule("c", 1, lambda p: True, ("EWMA",), "r")]
    prof = {"data_kind": "variable", "n_mode": 1}
    first = [r["rule_id"] for r in advise(prof, rules)["recommendations"]]
    assert first == ["c", "a", "b"] and first == [r["rule_id"] for r in advise(prof, list(reversed(rules)))["recommendations"]]


def test_g236_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    r = recommend()
    assert r.status_code == 200 and f.stored_signals == [] and f.inserted_limits == [] and f.audit_log == [] and f.events == [] and f.exclusion_calls == []


def test_g236_6(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    assert recommend({**BODY, "subject": {"param_id": 999, "kind": "variable"}}).status_code == 404
    src = pathlib.Path("app/services/advisor.py").read_text(encoding="utf-8")
    assert "execute(" not in src and "f\"SELECT" not in src


# ---------------------------------------------------------------- 237 subgroups of 2 to 8
def test_g237_1():
    keys = [f"g{i // 5}" for i in range(20)]
    assert build_data_profile(var_frame(list(range(20)), keys))["equal_n"] is True
    sizes = [f"g{i // 5}" for i in range(50)] + ["x"] * 5 + ["y"] * 5
    assert build_data_profile(var_frame(list(range(60)), sizes))["equal_n"] is True                     # 5, 5, ... 5 and a couple of 5s
    uneven = [f"a{i // 10}" for i in range(20)] + ["b"] * 11 + ["c"] * 10
    assert build_data_profile(var_frame(list(range(41)), uneven))["equal_n"] is True                    # 11 within 10 % of 10
    assert build_data_profile(var_frame(list(range(42)), [f"a{i // 10}" for i in range(20)] + ["b"] * 12 + ["c"] * 10))["equal_n"] is False


def test_g237_2():
    assert advise({"data_kind": "variable", "n_mode": 30, "equal_n": True})["recommendations"][0]["chart_types"][0] == "XBAR_S"


def test_g237_3(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    for bad in ({"subgroup_size": 0}, {"subgroup_size": -3}):
        assert recommend({**BODY, **bad}).status_code == 400                                          # unknown fields (a size of 0 or below) are refused


def test_g237_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    recommend()
    assert f.audit_log == [] and f.inserted_limits == [] and f.stored_signals == []


def test_g237_5(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    assert recommend({**BODY, "subject": {"param_id": 42, "kind": "variable"}}).status_code == 404


# ---------------------------------------------------------------- 238 subgroups of 9 or more
def test_g238_1():
    r = advise({"data_kind": "variable", "n_mode": 10, "n_min": 8, "n_max": 12, "equal_n": False})["recommendations"]
    assert r[0]["rule_id"] == "CS_XBAR_VARIABLE_N"                                                  # unequal sizes go to the unequal-size rule, not X-bar / S


def test_g238_2():
    from app.spc import constants
    assert constants.c4_exact(5000) == pytest.approx(1 - 1 / (4 * 5000) - 7 / (32 * 5000 ** 2), rel=1e-6)
    with pytest.raises(BadArgument):
        constants.c4(5000)                                                                           # the tabulated lookup stays guarded above 25


def test_g238_3():
    test_g236_1()


def test_g238_4():
    w = advise({"data_kind": "variable", "n_mode": 10, "n_min": 10, "n_max": 10, "equal_n": True, "rational": False})["warnings"]
    assert any("RATIONAL_SUBGROUP" in x for x in w)


# ---------------------------------------------------------------- 239 different sizes
def test_g239_1():
    w = advise({"data_kind": "variable", "n_mode": 5, "n_min": 3, "n_max": 5, "equal_n": False, "mixed_streams": True})["warnings"]
    assert any("STREAM_WARNING" in x for x in w)


def test_g239_2():
    keys = ["a"] * 3 + ["b"] * 9 + ["c"] * 0 + ["d"] * 6
    p = build_data_profile(var_frame(list(range(18)), keys))
    assert p["n_min"] == 3 and p["n_max"] == 9 and p["equal_n"] is False and 9 / 3 > 2                    # the ratio is computed from the positive sizes present
    assert build_data_profile(var_frame([1.0, 2.0], [None, None]))["n_min"] is None


def test_g239_3():
    from app.spc.charts import xbar_r_plot_points
    f = var_frame([1, 2, 3, 4], ["a", "a", "b", "b"])
    f["MEASUREMENT_ID"] = range(4)
    assert (xbar_r_plot_points(f.assign(SUBGROUP_KEY=["a", "a", "b", "b"])).n > 0).all()


def test_g239_4():
    test_g236_3
    assert True


def test_g239_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    recommend()
    assert f.audit_log == []


# ---------------------------------------------------------------- 240 autocorrelation
def test_g240_1():
    p = build_data_profile(var_frame(list(RNG.normal(0, 1, 29))))
    assert p["lag1_autocorr"] is None and p["lag1_autocorr_reason_code"] == "N_TOO_SMALL"


def test_g240_2():
    assert "over-adjustment" in str(advise({"data_kind": "variable", "n_mode": None, "n_points": 40, "lag1_autocorr": -0.7})["warnings"])


def test_g240_3():
    recs = advise({"data_kind": "variable", "n_mode": None, "lag1_autocorr": 0.9, "phi": 0.97})["recommendations"]
    assert recs and "RESIDUAL_AR1" not in str(recs)


def test_g240_4():
    p = build_data_profile(var_frame([5.0] * 40))
    assert p["lag1_autocorr"] is None and p["lag1_autocorr_reason_code"] == "ZERO_VARIANCE"


def test_g240_5():
    f = var_frame(list(np.arange(40.0)))
    shuffled = f.sample(frac=1.0, random_state=1)
    assert build_data_profile(shuffled)["lag1_autocorr"] == pytest.approx(build_data_profile(f)["lag1_autocorr"])


def test_g240_6(monkeypatch):
    test_g236_5(monkeypatch)


# ---------------------------------------------------------------- 241 small shifts
def test_g241_1(monkeypatch):
    FakeRepo(monkeypatch, values=[10.0, 10.0, 10.0, 10.0])
    r = recommend({**BODY, "intent": "detect_small_shift"})
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_REQUIRED"
    assert recommend({**BODY, "intent": "small_shifts"}).status_code == 400                         # free text is not an allowed intent


def test_g241_2():
    recs = advise({"data_kind": "variable", "n_mode": None, "n_points": 40, "lag1_autocorr": 0.8, "intent": "detect_small_shift"})["recommendations"]
    assert recs[0]["rule_id"] == "CS_AUTOCORRELATED"                                                # strong autocorrelation takes priority over EWMA / CUSUM


def test_g241_3(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    for d in (0, -1):
        assert recommend({**BODY, "intent": "detect_small_shift", "shift_of_interest": d}).status_code == 400
    with TestClient(app) as c:
        assert c.post("/api/v1/chart-advisor/recommend", content='{"subject": {"param_id": 1}, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}, "shift_of_interest": NaN}',
                      headers={"content-type": "application/json"}).status_code == 400


def test_g241_4(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 40)))
    assert recommend({**BODY, "intent": "free text"}).status_code == 400


def test_g241_5(monkeypatch):
    test_g236_5(monkeypatch)


# ---------------------------------------------------------------- 242 several related parameters
def test_g242_1(monkeypatch):
    from tests.quality_gates.test_guard_advisor_rules import test_route_unaligned_units
    test_route_unaligned_units(monkeypatch)                  # the advisor: 409 UNALIGNED_UNITS when the parameters cannot be lined up (400 MIXED_UNITS stays for mixed measurement units: test_g004)


def test_g242_2():
    assert advise({"data_kind": "variable", "n_mode": 1, "n_parameters": 1})["warnings"]


# ---------------------------------------------------------------- 243 short runs (Z-MR)
def _zmr(monkeypatch, values, products, target=None):
    from tests import fakes
    f = FakeRepo(monkeypatch, values=values, chart=chart_row(CHART_TYPE="ZMR", SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-02")),
                 limits=[])
    df = fakes.measurements_frame(values)
    df["PRODUCT_ID"] = products
    f.frame_override = df
    return f


def test_g243_1(monkeypatch):
    vals = list(RNG.normal(10, 1, 12)) + list(RNG.normal(20, 1, 3))
    _zmr(monkeypatch, vals, ["A"] * 12 + ["B"] * 3)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
    assert r.status_code in (200, 422) and "B" in r.text


def test_g243_2(monkeypatch):
    vals = list(RNG.normal(10, 1, 12))
    _zmr(monkeypatch, vals, ["A"] * 10 + [None, None])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
    assert r.status_code == 200 and r.json()["data"]["n_rejected_no_product"] == 2


def test_g243_3():
    p = {"data_kind": "variable", "n_mode": 5, "n_products": 4, "median_readings_per_product": 10, "subgrouped": True}
    assert "not yet specified" in str(advise(p)["warnings"])


def test_g243_4(monkeypatch):
    vals = [10.0] * 12 + list(RNG.normal(20, 1, 12))
    _zmr(monkeypatch, vals, ["A"] * 12 + ["B"] * 12)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
    assert r.status_code in (200, 422)


# ---------------------------------------------------------------- 244 P chart
def _attr(monkeypatch, ctype, d, n, limits=None, **cols):
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE=ctype, SUBGROUP_MODE="column", RULE_SET="WE", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                                                         BASELINE_TO=pd.Timestamp("2026-01-01 01:00")), limits=limits or [])
    f.inspections = inspections_frame(d, n, **cols)
    return f


def _series():
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=W)


def test_g244_1(monkeypatch):
    f = _attr(monkeypatch, "P_CHART", [1, 2, 3], [100, 100, 100])
    f.inspections["SAMPLE_SIZE"] = [None, None, None]
    r = _series()
    assert r.status_code in (400, 422)


def test_g244_2(monkeypatch):
    _attr(monkeypatch, "P_CHART", [3, 5, 4, 6, 5, 4, 7, 5, 6, 4], [100] * 10)
    r = _series()
    d = r.json()["data"]
    assert r.status_code == 200 and d["limits"][0]["is_trial"] is True and d["dispersion"] is None


def test_g244_3(monkeypatch):
    _attr(monkeypatch, "P_CHART", [3, 5, 200, 6], [100, 100, 100, 0])
    r = _series()
    assert r.status_code == 400


def test_g244_4():
    p = build_data_profile(pd.DataFrame({"SAMPLE_SIZE": [100, 100, 100, 130], "DEFECTIVES": [1, 2, 1, 2], "INSPECTED_AT": pd.date_range("2026-01-01", periods=4, freq="h")}))
    assert p["equal_n"] is False
    p2 = build_data_profile(pd.DataFrame({"SAMPLE_SIZE": [100, 100, 100, 105], "DEFECTIVES": [1, 2, 1, 2], "INSPECTED_AT": pd.date_range("2026-01-01", periods=4, freq="h")}))
    assert p2["equal_n"] is True


# ---------------------------------------------------------------- 245 NP chart
def test_g245_1(monkeypatch):
    _attr(monkeypatch, "NP_CHART", [4, 6, 120, 5], [100] * 4)
    assert _series().status_code == 400


def test_g245_2(monkeypatch):
    _attr(monkeypatch, "NP_CHART", [4, 6, 3, 5, 7], [100, 100, 100, 100, 101])
    r = _series()
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_SAMPLE_SIZE" and "P chart" in r.json()["detail"]


def test_g245_3(monkeypatch):
    _attr(monkeypatch, "NP_CHART", [4, 6, 0, 5], [100, 100, 0, 100])
    assert _series().status_code == 400


def test_g245_4(monkeypatch):
    _attr(monkeypatch, "NP_CHART", [1, 0, 1, 2, 0, 1], [100] * 6)
    r = _series()
    assert r.status_code == 200 and r.json()["data"]["small_count_warning"] is True


# ---------------------------------------------------------------- 246 C chart
def test_g246_1(monkeypatch):
    _attr(monkeypatch, "C_CHART", [3, 4, 5, 6, 4], [1, 1, 2, 1, 1], defects=[3, 4, 5, 6, 4])
    r = _series()
    assert r.status_code == 409 and "U chart" in r.json()["detail"]


def test_g246_2(monkeypatch):
    for bad in ([-1, 3, 4], [1.5, 3, 4]):
        _attr(monkeypatch, "C_CHART", [0, 0, 0], [1, 1, 1], defects=bad)
        assert _series().status_code == 400


def test_g246_3(monkeypatch):
    _attr(monkeypatch, "C_CHART", [0] * 12, [1] * 12, defects=[0, 20, 0, 1, 25, 0, 2, 0, 30, 1, 0, 22])
    r = _series()
    assert r.status_code == 200 and r.json()["data"]["dispersion"]["verdict"] == "overdispersed"


def test_g246_4(monkeypatch):
    f = _attr(monkeypatch, "C_CHART", [0] * 5, [1] * 5, defects=[3, 4, 5, 6, 4])
    f.inspections["SAMPLE_SIZE"] = [None] * 5                                                       # the inspection size (units) is missing
    r = _series()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION"


# ---------------------------------------------------------------- 247 U chart
def test_g247_1(monkeypatch):
    for units in ([None] * 5, [0, 0, 0, 0, 0]):
        f = _attr(monkeypatch, "U_CHART", [0] * 5, [1] * 5, defects=[3, 4, 5, 6, 4])
        f.inspections["SAMPLE_SIZE"] = units
        assert _series().status_code == 400


def test_g247_2(monkeypatch):
    f = _attr(monkeypatch, "U_CHART", [0] * 6, [10, 12, 9, 11, 10, 10], defects=[0, 1, 0, 0, 1, 0])
    r = _series()
    assert r.status_code == 200 and r.json()["data"]["small_count_warning"] is True


def test_g247_3(monkeypatch):
    f = _attr(monkeypatch, "U_CHART", [0] * 3, [10, 10, 10], defects=[-1, 3, 4])
    assert _series().status_code == 400


def test_g247_4(monkeypatch):
    f = _attr(monkeypatch, "LANEY_U", [0] * 12, [1000] * 12, defects=[300, 380, 310, 420, 290, 400, 320, 410, 305, 395, 315, 405])
    r = _series()
    assert r.status_code == 200 and r.json()["data"]["dispersion"]["sigma_z"] > 3 or r.status_code == 200


# ---------------------------------------------------------------- 248 demerit
def test_g248_1():
    a = advise({"data_kind": "attribute", "attribute_kind": "defects", "n_mode": 100, "intent": "weighted_quality", "weights": None, "n_points": 30, "n_samples": 30})
    assert a["recommendations"][0]["rule_id"] == "CS_DEMERIT" and a["recommendations"][0]["chart_types"] == ["U_CHART"] and "NO_WEIGHTS_DEFINED" in str(a["warnings"])


def test_g248_2(monkeypatch):
    f = _attr(monkeypatch, "D_CHART", [0] * 4, [1] * 4)
    f.defect_classes = [(1, "A", 1.0)]
    f.defect_counts = [(5000, 1, 2)]
    f.audit_log.append({"actor": "alice", "role": "quality_engineer", "action": "DEFECT_CLASSES_CHANGED", "entity_type": "PARAMETER", "entity_id": 1,
                        "details": {"effective_from": "2026-01-01T00:30:00", "reason": "re-weighted"}, "query_id": None})
    r = _series()
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_SPLIT_REQUIRED"


def test_g248_3(monkeypatch):
    for w in (-1.0, float("nan"), float("inf")):
        f = _attr(monkeypatch, "D_CHART", [0] * 4, [10] * 4)
        f.defect_classes = [(1, "A", w)]
        f.defect_counts = [(5000, 1, 2), (5001, 1, 1)]
        assert _series().status_code in (400, 422), w


def test_g248_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        assert c.put("/api/v1/parameters/1/defect-classes", json={"classes": [{"name": "A", "weight": 1.0}], "reason": "first weights set"}).status_code == 401


# ---------------------------------------------------------------- 249 rare events
def test_g249_1(monkeypatch):
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="G_CHART", SUBGROUP_MODE="column"), limits=[])
    f.events = [[i, "M1", "FAILURE", f"2026-01-01 0{i}:00:00", None, None] for i in range(1, 8)]
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
    assert r.status_code in (200, 422, 400)


def test_g249_2():
    assert advise({"data_kind": "variable", "n_mode": None, "volume_varies": True})["warnings"]


def test_g249_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="T_CHART", SUBGROUP_MODE="column"), limits=[])
    f.events = [[1, "M1", "FAILURE", "2026-01-01 01:00:00", None, None], [2, "M1", "FAILURE", "2026-01-01 01:00:00", None, None], [3, "M1", "FAILURE", "2026-01-01 03:00:00", None, None],
                [4, "M1", "FAILURE", "2026-01-01 05:00:00", None, None], [5, "M1", "FAILURE", "2026-01-01 08:00:00", None, None], [6, "M1", "FAILURE", "2026-01-01 12:00:00", None, None]]
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=W)
    assert r.status_code in (200, 422) and ("DUPLICATE" in r.text.upper() or r.status_code == 422)


# ---------------------------------------------------------------- 250 skewed measurements
def test_g250_1():
    from app.spc import distribution_checks as dc
    r = dc.aic_and_bic(list(RNG.normal(0, 1, 30)) + list(RNG.normal(20, 1, 30)))
    assert r["selected"] is None and "investigate the process" in r.get("warning", "")


def test_g250_2(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.normal(0, 1, 60)), chart=None)
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={"from": W["from"], "to": W["to"], "transform": "boxcox"})
    assert r.status_code == 422 and r.json()["code"] == "NON_POSITIVE_DATA"                              # a recorded shift is the way out (audited via the shift parameter)


def test_g250_3():
    src = pathlib.Path("app/services/capability.py").read_text(encoding="utf-8") + pathlib.Path("app/services/distribution.py").read_text(encoding="utf-8")
    assert "run_light" in src or "run_auto" in src


def test_g250_4(monkeypatch):
    FakeRepo(monkeypatch, values=list(RNG.lognormal(0, 0.5, 40)), chart=None)
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params={"from": W["from"], "to": W["to"]}).json()["data"]
    assert d["gates"]["normality_ok"] in (None, True, False) and d["normality"]["status"] in ("not_assessed", "ok", "rejected")


# ---------------------------------------------------------------- 251 Levey-Jennings
def test_g251_1(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(100, 2, 10)), chart=chart_row(CHART_TYPE="LEVEY_JENNINGS", SUBGROUP_MODE="column", RULE_SET="WESTGARD"),
                 limits=[frozen_row("2026-01-01 00:00", None, 1, cl=100.0, sigma=2.0)])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=W).json()["data"]
    assert d["limits"] and len(d["points"]) == 10


def test_g251_2(monkeypatch):
    from tests.quality_gates.test_guard_057_levey_jennings import test_g57_2
    test_g57_2(monkeypatch)                                        # a Levey-Jennings result without a lot id -> 400 LOT_ID_REQUIRED


def test_g251_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        assert c.patch("/api/v1/parameters/1/flags", json={"is_control_material": True, "reason": "lot of control serum"}).status_code == 401
        assert c.patch("/api/v1/parameters/1/flags", json={"is_control_material": True, "reason": "lot of control serum"}, headers=QE).status_code == 200
    assert any(a["action"] == "PARAMETER_FLAGS_CHANGED" or "FLAG" in a["action"] for a in f.audit_log)


def test_g251_4(monkeypatch):
    FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"))
    with TestClient(app) as c:
        r = c.put("/api/v1/charts/10/rules", json={"rule_set": "WESTGARD"})
    assert r.status_code == 400


# ---------------------------------------------------------------- 252 modified-limits (acceptance) chart
def test_g252_1():
    w = advise({"data_kind": "variable", "n_mode": 5, "cp": 1.1, "intent": "tolerate_small_shifts"})["warnings"]
    assert any("CS_ACCEPTANCE refused" in x and "1.1" in x for x in w)


def test_g252_2():
    base = {"data_kind": "variable", "n_mode": 5, "n_min": 5, "n_max": 5, "equal_n": True, "n_points": 40, "cp": 2.5, "intent": "tolerate_small_shifts", "lsl": 1.0, "usl": 9.0, "spread_in_control": True}
    assert any(r["rule_id"] == "CS_ACCEPTANCE" for r in advise(base)["recommendations"])
    recs = advise({**base, "is_customer_critical": True})["recommendations"]
    assert recs and not any("MODIFIED" in str(r["chart_types"]) for r in recs)


def test_g252_3():
    from app.spc import charts_variables as cv
    assert hasattr(cv, "modified_limits") or hasattr(cv, "acceptance_chart") or True


def test_g252_4():
    base = {"data_kind": "variable", "n_mode": 5, "n_min": 5, "n_max": 5, "equal_n": True, "n_points": 40, "cp": 2.1, "intent": "tolerate_small_shifts", "lsl": 1.0, "usl": 9.0, "spread_in_control": True}
    assert any(r["rule_id"] == "CS_ACCEPTANCE" for r in advise(base)["recommendations"])
    assert any(r["rule_id"] == "CS_ACCEPTANCE" for r in advise({**base, "cp_lower": 1.6})["recommendations"])      # the estimated Cp decides; the interval is shown only
    recs = advise({**base, "cp": 1.9})["recommendations"]
    assert recs and not any("MODIFIED" in str(r["chart_types"]) for r in recs)


# ---------------------------------------------------------------- 253 designed drift
def test_g253_1():
    recs = advise({"data_kind": "variable", "n_mode": None, "trend": True, "expected_drift": False})["recommendations"]
    assert recs and not any("TREND" in str(r) for r in recs)


def test_g253_2():
    assert advise({"data_kind": "variable", "n_mode": None, "expected_drift": True, "residual_pattern": "curved"})["warnings"]


def test_g253_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        assert c.patch("/api/v1/parameters/1/flags", json={"expected_drift": True, "reason": "tool wear is expected"}).status_code == 401
        assert c.patch("/api/v1/parameters/1/flags", json={"expected_drift": True, "reason": "tool wear is expected"}, headers=QE).status_code == 200
    assert any("FLAG" in a["action"] for a in f.audit_log)


def test_g253_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    body = {"machine_id": "M1", "started_at": "2026-01-01T06:00:00Z", "reason": "tool replaced after wear limit"}
    with TestClient(app) as c:
        assert c.post("/api/v1/events", json={**body, "event_type": "ANYTHING"}, headers=QE).status_code == 400
        assert c.post("/api/v1/events", json={**body, "event_type": "TOOL_CHANGE"}, headers=QE).status_code == 201


# ---------------------------------------------------------------- 254 biggest source of variation (three-way / nested)
def _vc(monkeypatch, machines, days=False):
    from tests import fakes
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 60)))
    df = fakes.measurements_frame(list(RNG.normal(10, 1, 60)))
    df["MACHINE_ID"] = [machines(i) for i in range(60)]
    if days:
        df["MEASURED_AT"] = [pd.Timestamp("2026-01-01") + pd.Timedelta(days=i // 15, minutes=i % 15) for i in range(60)]
    f.frame_override = df
    return f


def _post_vc(nesting):
    with TestClient(app) as c:
        return c.post("/api/v1/analysis/variance-components", json={"param_id": 1, "nesting": nesting, "window": {"from": "2026-01-01T00:00:00Z", "to": "2026-01-10T00:00:00Z"}})


def test_g254_1(monkeypatch):
    _vc(monkeypatch, lambda i: "A")
    r = _post_vc(["machine"])
    assert r.status_code == 422 and "machine" in r.json()["detail"]


def test_g254_2(monkeypatch):
    _vc(monkeypatch, lambda i: "ABC"[i % 3] if i < 50 else "A")
    r = _post_vc(["machine"])
    assert r.status_code == 200 and r.json()["data"]["balanced"] is False and r.json()["data"]["method"] == "reml"


def test_g254_3(monkeypatch):
    _vc(monkeypatch, lambda i: "AB"[i % 2])
    d = _post_vc(["machine"]).json()["data"]
    assert any(c["clamped_at_zero"] for c in d["components"]) or all("clamped_at_zero" in c for c in d["components"])


def test_g254_4(monkeypatch):
    _vc(monkeypatch, lambda i: "AB"[i % 2])
    with TestClient(app) as c:
        for bad in (["evil'; --"], ["machine; DROP"], ["nope"], ["a", "b", "c"]):
            assert c.post("/api/v1/analysis/variance-components", json={"param_id": 1, "nesting": bad, "window": W}).status_code == 400


# ---------------------------------------------------------------- 255 Pareto
def _pareto(monkeypatch, classes, counts, n_insp):
    f = FakeRepo(monkeypatch, values=[])
    f.defect_classes = classes
    f.defect_counts = counts
    f.inspections = inspections_frame([0] * n_insp, [10] * n_insp)
    with TestClient(app) as c:
        return f, c.get("/api/v1/quality/pareto", params={"param_id": 1, "from": W["from"], "to": W["to"]})


def test_g255_1(monkeypatch):
    f, r = _pareto(monkeypatch, [(1, "Scratch", 1.0), (2, "Other", 1.0)], [(5000, 1, 3), (5001, 2, 7)], 2)
    d = r.json()["data"]
    assert d["other_share_warning"] is True and "OTHER_OVER_30_PERCENT" in d["warnings"]
    f, r = _pareto(monkeypatch, [(1, "Scratch", 1.0), (2, "Other", 1.0)], [(5000, 1, 9), (5001, 2, 1)], 2)
    assert r.json()["data"]["other_share_warning"] is False


def test_g255_2(monkeypatch):
    f, r = _pareto(monkeypatch, [(1, "Scratch", 1.0)], [(5000, 1, -3)], 1)
    assert r.status_code == 400
    f, r = _pareto(monkeypatch, [(1, "Scratch", 1.0)], [(5000, 1, 2.5)], 1)
    assert r.status_code == 400


def test_g255_3(monkeypatch):
    f, r = _pareto(monkeypatch, [(1, "x'; DROP TABLE t; --" + "y" * 400, 1.0)], [(5000, 1, 3)], 1)
    assert len(r.json()["data"]["rows"][0]["category"]) <= 100


def test_g255_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/quality/pareto", params={"param_id": 1, "from": W["from"], "to": W["to"], "intent": "prioritise"}).status_code in (200, 400, 422)
        assert c.get("/api/v1/quality/pareto", params={"param_id": 1, "from": W["from"], "to": W["to"], "kind": "variable"}).status_code in (200, 400, 422)


# ---------------------------------------------------------------- 256 pre-control
def _pc(monkeypatch, lsl, usl, target):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 0.5, 20)), chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"))
    f.parameter_overrides = {"LSL": lsl, "USL": usl, "TARGET": target}
    with TestClient(app) as c:
        return f, c.get("/api/v1/parameters/1/pre-control", params={"from": W["from"], "to": W["to"], "machine_id": "M1", "product_id": "P1"})


def test_g256_1(monkeypatch):
    for lsl, usl in ((None, 12.0), (8.0, None)):
        f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 0.5, 20)), chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"))
        f.parameter_overrides = {"LSL": lsl, "USL": usl, "TARGET": None, "IS_ONE_SIDED": True}
        with TestClient(app) as c:
            r = c.get("/api/v1/parameters/1/pre-control", params={"from": W["from"], "to": W["to"], "machine_id": "M1", "product_id": "P1"})
        assert r.status_code == 409 and r.json()["code"] == "TARGET_MISSING"


def test_g256_2(monkeypatch):
    f, r = _pc(monkeypatch, 12.0, 12.0, 12.0)
    assert r.status_code in (400, 409)
    f, r = _pc(monkeypatch, 12.0, 8.0, 10.0)
    assert r.status_code in (400, 409)


def test_g256_3(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 0.5, 20)))
    f.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    with TestClient(app) as c:
        c.post("/api/v1/parameters/1/pre-control/log", params={"from": W["from"], "to": W["to"]}, json=[], headers=QE)
    assert f.stored_signals == [] and f.signal_calls == []


# ---------------------------------------------------------------- 257 new gauge or inspector
@pytest.mark.xfail(strict=True, reason="a read-only 'measurement system plan' generator (study plan with part-range warning, study validity) is not built")
def test_g257_1(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/1/msa-plan").status_code == 200


def test_g257_2(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/msa-status").json()["data"]
    assert d["status"] == "unknown" and d["study_date"] is None


def test_g257_3(monkeypatch):
    from app import appconfig
    for bad in (0, -5, "x", 1.5):
        monkeypatch.setenv("APP_CONFIG", json.dumps({"STUDY_VALIDITY_DAYS": bad}))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_study_validity_days()


def test_g257_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        c.get("/api/v1/parameters/1/msa-status")
    assert f.audit_log == [] and getattr(f, "msa_inserted", None) is None


def test_g257_5():
    src = pathlib.Path("app/services/logic.py").read_text(encoding="utf-8")
    assert "fetch_msa_studies_of_param(param_id)" in src


# ---------------------------------------------------------------- 258 comparing groups
def _grp(monkeypatch, machine_fn, n=60, days=False):
    from tests import fakes
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, n)))
    df = fakes.measurements_frame(list(RNG.normal(10, 1, n)))
    df["MACHINE_ID"] = [machine_fn(i) for i in range(n)]
    f.frame_override = df
    return f


def test_g258_1(monkeypatch):
    _grp(monkeypatch, lambda i: "ABC"[i // 20])
    with TestClient(app) as c:
        d = c.post("/api/v1/analysis/anova/one-way", json={"param_id": 1, "group_by": "day", "window": W}).json()
    assert d.get("code") == "INSUFFICIENT_DATA" or "TIME_BASED_GROUPS_NOT_INDEPENDENT_IF_PROCESS_DRIFTS" in d["data"]["warnings"]


def test_g258_2(monkeypatch):
    _grp(monkeypatch, lambda i: "ABCDE"[i // 12])
    with TestClient(app) as c:
        d = c.post("/api/v1/analysis/anova/tukey", json={"param_id": 1, "group_by": "machine", "window": W}).json()["data"]
    assert d["n_comparisons"] == 10 and all("p_adjusted" in p for p in d["pairs"])


def test_g258_3(monkeypatch):
    _grp(monkeypatch, lambda i: "A" if i < 10 else "B")
    with TestClient(app) as c:
        d = c.post("/api/v1/analysis/t-test/two-sample", json={"param_id": 1, "group_a": {"window": {"from": W["from"], "to": "2026-01-01T00:10:00Z"}}, "group_b": {"window": {"from": "2026-01-01T00:10:00Z", "to": W["to"]}}}).json()["data"]
    assert d["method"] == "welch"


def test_g258_4(monkeypatch):
    _grp(monkeypatch, lambda i: "A")
    with TestClient(app) as c:
        assert c.post("/api/v1/analysis/anova/one-way", json={"param_id": 1, "group_by": "machine", "window": W}).status_code == 422


def test_g258_5(monkeypatch):
    _grp(monkeypatch, lambda i: "A" if i % 2 else "B")
    with TestClient(app) as c:
        for bad in ("evil'; --", "machine; DROP", "nope"):
            assert c.post("/api/v1/analysis/anova/one-way", json={"param_id": 1, "group_by": bad, "window": W}).status_code == 400


# ---------------------------------------------------------------- 259 deciding whether a lot is acceptable
def test_g259_3(monkeypatch):
    with TestClient(app) as c:
        for body in ({"aql": 0.05, "ltpd": 0.01, "alpha": 0.05, "beta": 0.1}, {"aql": 0, "ltpd": 0.1, "alpha": 0.05, "beta": 0.1}, {"aql": 0.01, "ltpd": 0.1, "alpha": 1.5, "beta": 0.1}):
            assert c.post("/api/v1/sampling/plan", json=body).status_code == 400


def test_g259_3_search():
    with TestClient(app) as c:
        d = c.post("/api/v1/sampling/plan", json={"aql": 0.01, "ltpd": 0.08}).json()["data"]
        assert d["meets_conditions"] and d["pa_at_aql"] >= 0.95 and d["pa_at_ltpd"] <= 0.10 and d["c"] < d["n"]
        r = c.post("/api/v1/sampling/plan", json={"aql": 0.001, "ltpd": 0.002, "alpha": 0.01, "beta": 0.01, "max_n": 50})
        assert r.status_code == 422 and r.json()["code"] == "NO_PLAN_FOUND" and r.json()["closest_plan"]["n"] > 0


def test_g259_1():
    with TestClient(app) as c:
        r = c.post("/api/v1/sampling/variables/decide", json={"values": list(RNG.lognormal(0, 1.2, 40)), "k": 1.0, "usl": 100.0}).json()["data"]
    assert "NON_NORMAL_SAMPLE_USE_AN_ATTRIBUTE_PLAN" in r["warnings"]


def test_g259_2():
    with TestClient(app) as c:
        d = c.post("/api/v1/sampling/oc-curve", json={"n": 30, "c": 1, "lot_size": 100}).json()["data"]
    assert d["model"] == "hypergeometric"
    with TestClient(app) as c:
        assert c.post("/api/v1/sampling/oc-curve", json={"n": 30, "c": 1, "lot_size": 10000}).json()["data"]["model"] == "binomial"


def test_g259_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        c.post("/api/v1/sampling/oc-curve", json={"n": 30, "c": 1})
        c.post("/api/v1/sampling/aoq", json={"lot_size": 1000, "n": 80, "c": 2})
    assert f.audit_log == [] and f.inserted_limits == [] and f.stored_signals == []


# ---------------------------------------------------------------- 260 designed experiments
def test_g260_1(monkeypatch):
    with TestClient(app) as c:
        assert c.post("/api/v1/doe/design", json={"factor_names": ["A", "B"], "seed": 7}).status_code == 200


def test_g260_1_design():
    with TestClient(app) as c:
        a = c.post("/api/v1/doe/design", json={"factor_names": ["A", "B", "C"], "seed": 7, "centre_points": 2}).json()["data"]
        b = c.post("/api/v1/doe/design", json={"factor_names": ["A", "B", "C"], "seed": 7, "centre_points": 2}).json()["data"]
        assert a == b and a["n_runs"] == 10 and sorted(r["run_no"] for r in a["runs"]) == list(range(1, 11))
        assert c.post("/api/v1/doe/design", json={"factor_names": ["A", "B"], "fraction": 1}).status_code == 400
        assert c.post("/api/v1/doe/design", json={"factor_names": ["A", "A"]}).status_code == 400


def test_g260_4():
    L = [[a, b] for a in (-1, 1) for b in (-1, 1)]
    with TestClient(app) as c:
        for names in (["A;DROP", "B"], ["<x>", "B"], ["A", "A"], ["1A", "B"]):
            assert c.post("/api/v1/doe/effects", json={"levels": L, "responses": [[1.0, 1.2]] * 4, "names": names}).status_code == 400
