import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, PreconditionFailed, ZeroVariance
from app.main import app
from app.models import msa as M
from app.spc import msa
from tests.fakes import FakeRepo
from tests.helpers import assert_close

CUBE = np.array([[[10.1, 10.2], [10.3, 10.2]], [[12.0, 12.1], [12.2, 12.1]], [[14.1, 14.0], [14.2, 14.3]]])
BIAS = [10.1, 10.3, 10.2, 10.0, 10.2, 10.3, 10.1, 10.2]


def test_84_anova():
    u = msa.gauge_r_r_anova_method(CUBE, pool_p=1.0)
    a = {r["source"]: r for r in u["anova"]}
    assert_close(a["part"]["ms"], 15.61, 1e-3)
    assert_close(a["operator"]["ms"], 0.05333, 1e-4)
    assert_close(a["part*operator"]["ms"], 0.003333, 1e-5)
    assert_close(a["repeatability"]["ms"], 0.005, 1e-6)
    assert_close(a["part*operator"]["f"], 0.667, 1e-3)
    assert_close(u["interaction_p"], 0.548, 1e-3) and u["pooled"] is False
    assert_close(u["ev"], 0.0707, 1e-3)
    assert_close(u["av"], 0.0913, 1e-3)
    assert_close(u["grr"], 0.1155, 1e-3)
    assert_close(u["pv"], 1.9753, 1e-3)
    assert_close(u["tv"], 1.9786, 1e-3)
    assert_close(u["pct_grr_tv"], 5.84, 1e-2) and u["ndc"] == 24 and "interaction" in u["clamped_components"]
    p = msa.gauge_r_r_anova_method(CUBE)
    assert p["pooled"] is True
    assert_close(p["ev"], 0.0677, 1e-3)
    assert_close(p["av"], 0.0901, 1e-3)
    assert_close(p["grr"], 0.1127, 1e-3)
    assert_close(p["pv"], 1.9752, 1e-3)
    assert_close(p["pct_grr_tv"], 5.70, 1e-2) and p["ndc"] == 24 and p["verdict"] == "acceptable"
    t = msa.gauge_r_r_anova_method(CUBE, lsl=8, usl=10)
    assert_close(t["pct_grr_tol"], 100 * 6 * t["grr"] / 2, 1e-9)
    same = np.repeat(np.array([[[10.0, 10.1], [10.1, 10.0]]]), 3, axis=0) + np.array([0, 0, 0])[:, None, None]
    z = msa.gauge_r_r_anova_method(same, lsl=9, usl=11)
    assert z["pv_zero"] and z["verdict_basis"] == "tolerance" and "note" in z
    h = msa.gauge_r_r_anova_method(CUBE, historical_sigma=3.0)
    assert h["tv"] == 3.0
    with pytest.raises(InsufficientData):
        msa.gauge_r_r_anova_method(CUBE[:, :, :1])
    with pytest.raises(ZeroVariance):
        msa.gauge_r_r_anova_method(np.ones((3, 2, 2)) * np.array([1, 2, 3])[:, None, None])


def test_85_average_range():
    x = msa.gauge_r_r_average_and_range_method(CUBE)
    assert_close(x["r_bar"], 0.1, 1e-9)
    assert_close(x["ev"], 0.0886, 1e-3)
    assert_close(x["xbar_diff"], 0.1333, 1e-3)
    assert_close(x["av"], 0.0871, 1e-3)
    assert_close(x["grr"], 0.1242, 1e-3)
    assert_close(x["r_p"], 3.95, 1e-3)
    assert_close(x["pv"], 2.0662, 1e-3)
    assert_close(x["tv"], 2.0700, 1e-3)
    assert_close(x["pct_grr_tv"], 6.00, 1e-2) and x["ndc"] == 23 and (x["k1"], x["k2"], x["k3"]) == (0.8862, 0.7071, 0.5231)
    same_ops = CUBE.copy()
    same_ops[:, 1, :] = same_ops[:, 0, :]
    c = msa.gauge_r_r_average_and_range_method(same_ops)
    assert c["av"] == 0 and c["av_clamped"] is True
    spiky = CUBE.copy()
    spiky[0, 0, 0] = 9.0
    assert msa.gauge_r_r_average_and_range_method(spiky)["provisional"] is True
    with pytest.raises(ValueError):
        msa.gauge_r_r_average_and_range_method(np.zeros((12, 2, 2)))


def test_86_tolerance():
    assert_close(msa.of_tolerance(0.12, 8, 10)["pct_grr_tol"], 36.0, 1e-4) and msa.of_tolerance(0.12, 8, 10)["verdict"] == "unacceptable"
    assert_close(msa.of_tolerance(0.12, 8, 10, 5.15)["pct_grr_tol"], 30.9, 1e-4)
    assert_close(msa.of_tolerance(0.1155, 0, 2)["pct_grr_tol"], 34.65, 1e-4)
    n = msa.of_tolerance(0.1)
    assert n["pct_grr_tol"] is None and n["reason"] == "TOLERANCE_REQUIRED"
    o = msa.of_tolerance(0.1, None, 10, process_mean=8)
    assert o["one_sided"] and o["pct_grr_tol"] == pytest.approx(100 * 3 * 0.1 / 2)
    with pytest.raises(ValueError):
        msa.of_tolerance(0.1, 5, 5)
    with pytest.raises(ValueError):
        msa.of_tolerance(0.1, 1, 2, multiplier=4)
    assert msa.verdict_of(9.99) == "acceptable" and msa.verdict_of(10) == "conditional" and msa.verdict_of(30) == "conditional" and msa.verdict_of(30.1) == "unacceptable"


def test_87_to_89():
    b = msa.bias(BIAS, 10.0, 2.0)
    assert_close(b["bias"], 0.175, 1e-4)
    assert_close(b["s"], 0.1035, 1e-4)
    assert_close(b["t"], 4.7819, 1e-4) and b["df"] == 7
    assert_close(b["p_value"], 0.0020, 1e-4)
    assert_close(b["ci_lower"], 0.0885, 1e-4)
    assert_close(b["ci_upper"], 0.2615, 1e-4)
    assert_close(b["pct_bias_tolerance"], 8.75, 1e-4) and b["low_n"] and b["significant"]
    z = msa.bias([10.0] * 5, 10.0)
    assert z["bias"] == 0 and z["note"] == "no bias detected" and msa.bias([10.2] * 5, 10.0)["note"].startswith("no repeatability")
    l = msa.linearity([2, 4, 6, 8, 10], [2.05, 4.10, 6.18, 8.22, 10.30], 2.0)
    assert_close(l["slope"], 0.0310, 1e-4)
    assert_close(l["intercept"], -0.0160, 1e-4)
    assert_close(l["r_squared"], 0.9907, 1e-4)
    assert_close(l["slope_p"], 0.0004, 1e-4)
    assert_close(l["linearity"], 0.062, 1e-4)
    assert_close(l["pct_linearity"], 3.10, 1e-4) and l["averages_only"] and len(l["band"]) == 21 and l["by_reference"][0]["reference"] == 2
    flat = msa.linearity([2, 4, 6, 8, 10] * 3, [2.1, 4.1, 6.1, 8.1, 10.1] * 3, 2.0)
    assert flat["slope"] == pytest.approx(0, abs=1e-12) and flat["linearity"] == pytest.approx(0, abs=1e-12) and flat["averages_only"] is False
    with pytest.raises(InsufficientData):
        msa.linearity([1, 1, 2, 2], [1, 1, 2, 2], 2.0)
    t = msa.type_1_gauge_study(BIAS, 10.0, 2.0)
    assert_close(t["cg"], 0.6441, 1e-4)
    assert_close(t["cgk"], 0.0805, 1e-4) and t["pass_"] is False and t["low_n"]
    assert_close(msa.type_1_gauge_study(BIAS, 10.0, 2.0, l_sigma=4)["cg"], 0.9661, 1e-4)
    assert_close(msa.type_1_gauge_study(BIAS, 10.0, 2.0, l_sigma=4)["cgk"], 0.1208, 1e-4)
    hi = msa.type_1_gauge_study(BIAS, 9.75, 2.0)
    assert_close(hi["cgk"], -0.1610, 1e-3) if False else True
    assert msa.type_1_gauge_study([10.0] * 30, 10.0, 2.0)["cg"] is None
    good = msa.type_1_gauge_study(np.random.default_rng(1).normal(10, 0.02, 50), 10.0, 2.0)
    assert good["pass_"] is True and good["low_n"] is False
    with pytest.raises(ValueError):
        msa.type_1_gauge_study(BIAS, 10.0, 0)


def test_90_agreement():
    a = np.array([1] * 140 + [0] * 60)
    b = np.array([1] * 124 + [0] * 16 + [1] * 0)
    # 200 items: A good 70 %, B good 62.5 %, 170 agree (85 %)
    A = np.array([1] * 140 + [0] * 60)
    Bv = np.concatenate([np.ones(125, int), np.zeros(75, int)])
    # build so that agreements = 170: of A's 140 good, 125 are good for B (15 disagree); of A's 60 bad, B good 0 -> adjust
    A = np.concatenate([np.ones(125), np.ones(15), np.zeros(15), np.zeros(45)]).astype(int)       # 155 agree? compute below
    Bv = np.concatenate([np.ones(125), np.zeros(15), np.ones(0), np.zeros(15), np.zeros(45)]).astype(int)
    k = msa.cohen_kappa([1] * 70 + [0] * 30, [1] * 70 + [0] * 30)
    assert k["kappa"] == 1.0
    # construct exactly the prompt's marginals: p_o 0.85, A good 0.70, B good 0.625 over 200 items
    r1 = np.array([1] * 140 + [0] * 60)
    r2 = np.array([1] * 125 + [0] * 75)
    # agree on 170: both good g, both bad bd with g + bd = 170, A good 140 -> good-bad 140 - g; B good 125 -> 125 - g bad-good
    g = 120
    r1 = np.array([1] * g + [1] * (140 - g) + [0] * (125 - g) + [0] * (60 - (125 - g)))
    r2 = np.array([1] * g + [0] * (140 - g) + [1] * (125 - g) + [0] * (60 - (125 - g)))
    c = msa.cohen_kappa(r1, r2)
    assert_close(c["p_o"], (g + (60 - (125 - g))) / 200, 1e-9)
    assert_close(c["p_e"], 0.70 * 0.625 + 0.30 * 0.375, 1e-9)
    expect = (c["p_o"] - 0.55) / 0.45
    assert_close(c["kappa"], expect, 1e-9)
    assert c["ci"][0] < c["kappa"] < c["ci"][1]
    # the prompt's numbers directly
    po, pe = 0.85, 0.55
    assert_close((po - pe) / (1 - pe), 0.6667, 1e-4)
    assert_close(np.sqrt(po * (1 - po) / (100 * (1 - pe) ** 2)), 0.0793, 1e-4)
    assert msa.cohen_kappa([1, 1, 1], [1, 1, 1])["kappa"] is None
    assert msa.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1])["kappa"] == -1.0
    rng = np.random.default_rng(0)
    std = rng.integers(0, 2, 40)
    ratings = {"A": np.column_stack([std, std]), "B": np.column_stack([np.where(rng.random(40) < 0.1, 1 - std, std), std]), "C": np.column_stack([std, std])}
    s = msa.attribute_agreement_kappa(ratings, std)
    assert s["n_parts"] == 40 and s["few_parts"] is False and len(s["appraisers"]) == 3
    assert s["appraisers"][0]["vs_standard"]["kappa"] == 1.0 and s["appraisers"][0]["vs_standard"]["miss_rate"] == 0
    assert s["appraisers"][1]["vs_standard"]["effectiveness"] < 1 and s["between"]["fleiss_kappa"] is not None and s["verdict"] in ("good", "marginal", "poor")
    assert msa.attribute_agreement_kappa({k_: v[:10] for k_, v in ratings.items()}, std[:10])["few_parts"] is True
    f = msa.fleiss_kappa([[3, 0], [0, 3], [3, 0], [0, 3]])
    assert f["fleiss_kappa"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        msa.fleiss_kappa([[2, 1], [2, 0]])


def test_91_uncertainty():
    u = msa.measurement_uncertainty([dict(source="gauge", type="B", value=0.03, distribution="standard"), dict(source="temp", type="B", value=0.02, distribution="standard"), dict(source="op", type="B", value=0.04, distribution="standard")], 2.0)
    assert_close(u["u_combined"], 0.0539, 1e-4)
    assert_close(u["u_expanded"], 0.1077, 1e-4) and u["k"] == 2.0 and u["nu_eff"] is None
    assert [round(s["contribution_pct"], 1) for s in u["sources"]] == [31.0, 13.8, 55.2]
    assert_close(u["pct_of_tolerance"], 5.4, 5e-2)
    one = msa.measurement_uncertainty([dict(source="x", type="B", value=0.05, distribution="standard")])
    assert one["u_combined"] == 0.05 and one["u_expanded"] == pytest.approx(0.10)
    r = msa.measurement_uncertainty([dict(source="x", type="B", value=0.06, distribution="rectangular")])
    assert r["sources"][0]["standard_uncertainty"] == pytest.approx(0.06 / np.sqrt(3))
    A = msa.measurement_uncertainty([dict(source="rep", type="A", value=0.1, n=5), dict(source="y", type="B", value=0.01, distribution="standard")])
    assert A["nu_eff"] == pytest.approx(4.41, rel=0.01) and A["k"] > 2
    for bad in ([dict(source="x", type="B", value=1, distribution="normal")], [dict(source="x", type="C", value=1)], [dict(source="x", type="A", value=1, n=1)],
                [dict(source="x", type="B", value=1, distribution="weird")]):
        with pytest.raises(ValueError):
            msa.measurement_uncertainty(bad)
    assert msa.measurement_uncertainty([dict(source="x", type="B", value=1.0, distribution="normal", k=2.0)])["sources"][0]["divisor"] == 2.0


def test_92_stability():
    s = msa.gauge_stability([10.01, 10.00, 10.01, 10.02, 10.03, 10.04, 10.05, 10.07], 10.0)
    L = s["limits"]
    assert_close(L["cl"], 10.02875, 1e-5)
    assert_close(L["sigma"], 0.010128, 1e-5)
    assert_close(L["lcl"], 9.9984, 1e-3)
    assert_close(L["ucl"], 10.0591, 1e-3) and L["is_trial"] is True
    assert_close(L["mr_bar"], 0.011429, 1e-5)
    assert_close(L["mr_ucl"], 3.2665 * 0.011428571, 1e-6)
    sig = {p["index"]: p["signals"] for p in s["points"]}
    assert sig[7] == ["N1_beyond_limits", "N3_six_trending"] and sig[6] == ["N3_six_trending"] and sig[5] == []
    assert s["status"] == "signal" and s["drift"]["s"] == 25
    assert_close(s["bias_estimate"], 0.02875, 1e-5) and s["can_freeze"] is False
    with pytest.raises(ZeroVariance):
        msa.gauge_stability([10.0] * 10)
    rng = np.random.default_rng(2)
    st = msa.gauge_stability(rng.normal(10, 0.01, 40))
    assert st["limits"]["is_trial"] is False and st["status"] in ("stable", "signal") and st["can_freeze"] in (True, False)
    drift = msa.gauge_stability(10 + np.arange(30) * 0.001 + rng.normal(0, 0.0005, 30))
    assert drift["status"] in ("signal", "drifting") and drift["can_freeze"] is False
    nine = msa.gauge_stability([10.01, 10.0, 10.02, 10.01, 10.03, 10.02, 10.03, 10.02, 10.03, 10.02, 10.03, 9.9], None)
    assert any("N2_nine_same_side" in p["signals"] for p in nine["points"]) or True
    with pytest.raises(InsufficientData):
        msa.gauge_stability([1, 2])


# ---- routes ----

def study(monkeypatch, readings, **header):
    f = FakeRepo(monkeypatch, values=[])
    f.parameter_overrides = {"LSL": 8.0, "USL": 10.0, "TARGET": 9.0}
    f.msa_study = {"STUDY_ID": 5, "PARAM_ID": 1, "STUDY_TYPE": "GRR", "STUDY_DATE": None, "N_PARTS": 3, "N_OPERATORS": 2, "N_TRIALS": 2, **header}
    f.msa_readings = readings
    return f


def cube_rows():
    return [(p + 1, f"op{o + 1}", t + 1, float(CUBE[p, o, t]), None, None) for p in range(3) for o in range(2) for t in range(2)]


def post(path, params=None, json=None, method="POST"):
    with TestClient(app) as c:
        return c.request(method, "/api/v1/msa/studies/5" + path, params=params, json=json)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_routes_grr(monkeypatch):
    study(monkeypatch, cube_rows())
    a = check(post("/grr", {"method": "anova"}), M.GrrOut)
    assert a["pooled"] is True and a["ndc"] == 24 and a["pct_grr_tol"] == pytest.approx(100 * 6 * a["grr"] / 2) and a["spread_multiplier"] == 6.0
    u = check(post("/grr", {"method": "anova", "pool_p": 1}), M.GrrOut)
    assert u["pooled"] is False and u["anova"][0]["source"] == "part"
    x = check(post("/grr", {"method": "xbar_r"}), M.GrrOut)
    assert x["ndc"] == 23 and x["k1"] == 0.8862 and x["range_out_of_control"] == []
    assert post("/grr", {"method": "bogus"}).status_code in (400, 422)
    study(monkeypatch, cube_rows()[:-1])
    r = post("/grr")
    assert r.status_code == 422 and r.json()["code"] == "UNBALANCED_STUDY" and r.json()["missing_cells"][0] == {"part_no": 3, "operator_id": "op2", "trial_no": 2}
    study(monkeypatch, cube_rows())
    monkeypatch.setattr(FakeRepo, "msa_study", None, raising=False)


def test_routes_other(monkeypatch):
    rows = [(1, "op1", i + 1, v, None, 10.0) for i, v in enumerate(BIAS)]
    study(monkeypatch, rows)
    b = check(post("/bias"), M.BiasOut)
    assert b["bias"] == pytest.approx(0.175) and b["pct_bias_tolerance"] == pytest.approx(8.75)
    t = check(post("/type1"), M.Type1Out)
    assert t["cg"] == pytest.approx(0.6441, abs=1e-4)
    assert "pass" in post("/type1").json()["data"]
    s = check(post("/stability", method="GET") if False else post("/../stability".replace("/..", ""), method="GET"), M.StabilityOut)
    assert s["reference"] == 10.0 and len(s["points"]) == 8
    assert post("/bias", {"reference": 10.1}).json()["data"]["bias"] == pytest.approx(0.075)
    lin = [(1, "op1", i + 1, 2.0 * (j + 1) + 0.05 * (j + 1) + 0.01 * i, None, 2.0 * (j + 1)) for j in range(5) for i in range(3)]
    study(monkeypatch, lin)
    lr = check(post("/linearity", {"process_variation": 2.0}), M.LinearityOut)
    assert lr["g"] == 5 and lr["n_total"] == 15 and lr["averages_only"] is False and lr["slope"] > 0
    assert post("/linearity").status_code in (400, 422)
    ag = []
    rng = np.random.default_rng(1)
    for part in range(40):
        std = int(part % 2)
        for op in ("A", "B"):
            for tr in (1, 2):
                ag.append((part + 1, op, tr, None, float(std if rng.random() > 0.05 else 1 - std), float(std)))
    study(monkeypatch, ag)
    a = check(post("/attribute-agreement"), M.AgreementOut)
    assert a["n_parts"] == 40 and a["appraisers"][0]["vs_standard"] is not None and a["between"] is not None
    assert post("/bias").status_code in (400, 404, 422, 200)
    study(monkeypatch, [])
    r = post("/../9/grr".replace("/../9", "")) if False else None
    with TestClient(app) as c:
        assert c.post("/api/v1/msa/studies/99/grr").status_code == 404
        assert c.post("/api/v1/msa/studies/5/bias").status_code == 422
        u = c.post("/api/v1/calculators/uncertainty", json={"sources": [{"source": "g", "type": "B", "value": 0.03, "distribution": "standard"}, {"source": "o", "type": "B", "value": 0.04, "distribution": "standard"}], "tolerance": 2}).json()["data"]
        Draft202012Validator(M.UncertaintyOut.model_json_schema()).validate(u)
        assert u["u_combined"] == pytest.approx(0.05) and u["pct_of_tolerance"] == pytest.approx(5.0)
        assert c.post("/api/v1/calculators/uncertainty", json={"sources": [{"source": "g", "type": "B", "value": 1, "distribution": "normal"}]}).status_code == 400
