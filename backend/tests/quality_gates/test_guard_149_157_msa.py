"""Guardrails items 149-157: gauge R&R (ANOVA, X-bar/R), % tolerance, bias, linearity, Type 1, kappa, uncertainty, stability. Names: test_g<item>_<k>."""
import inspect

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData, ZeroVariance
from app.main import app
from app.spc import msa
from tests.fakes import FakeRepo

RNG = np.random.default_rng(149)
PART = np.array([10.0, 10.5, 11.0, 9.5, 10.2])


def cube_rows(parts=5, ops=2, trials=2, noise=0.02, part_effect=True, ref=None):
    rows = []
    for p in range(parts):
        for o in range(ops):
            for t in range(trials):
                v = (PART[p] if part_effect else 10.0) + RNG.normal(0, noise)
                rows.append((p + 1, f"op{o + 1}", t + 1, float(v), None, ref))
    return rows


def study(monkeypatch, readings, **header):
    f = FakeRepo(monkeypatch, values=[])
    f.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    f.msa_study = {"STUDY_ID": 5, "PARAM_ID": 1, "STUDY_TYPE": "GRR", "STUDY_DATE": None, "N_PARTS": 5, "N_OPERATORS": 2, "N_TRIALS": 2, **header}
    f.msa_readings = readings
    return f


def post(path, params=None, json=None, method="POST", headers=None):
    with TestClient(app) as c:
        return c.request(method, "/api/v1/msa/studies/5" + path, params=params, json=json, headers=headers)


QE = {"X-User": "alice", "X-Role": "quality_engineer"}


# ---------------------------------------------------------------- 149 ANOVA GRR
def test_g149_1(monkeypatch):
    rows = cube_rows()
    study(monkeypatch, rows[:-1])
    r = post("/grr")
    assert r.status_code == 422 and r.json()["code"] == "UNBALANCED_STUDY" and r.json()["missing_cells"]
    study(monkeypatch, rows + [(6, "op1", 1, 10.0, None, None)])
    assert post("/grr").status_code == 422                                          # a part measured by one operator only: no imputation


def test_g149_2():
    y = np.array([[[10.0, 10.1], [10.0, 10.1]], [[10.5, 10.6], [10.5, 10.6]], [[11.0, 11.1], [11.0, 11.1]]])
    r = msa.gauge_r_r_anova_method(y)
    assert isinstance(r["clamped_components"], list) and r["grr"] >= 0
    y2 = RNG.normal(10, 1, (3, 3, 2))
    assert "clamped_components" in msa.gauge_r_r_anova_method(y2, pool_p=1.0)


def test_g149_3():
    y = RNG.normal(10, 0.05, (4, 2, 3))
    y = np.broadcast_to(y.mean(axis=(0, 1, 2)), y.shape) + (y - y.mean(axis=2, keepdims=True))      # identical part means
    r = msa.gauge_r_r_anova_method(y, lsl=9.0, usl=11.0)
    assert r["pv_zero"] is True and r["process_variation_judgement"] == "unable" and r["verdict_basis"] == "tolerance"
    assert r["pct_grr_tv"] == pytest.approx(100.0) and "tolerance" in r["note"]


def test_g149_4(monkeypatch):
    for shape in ((1, 3, 2), (3, 1, 2), (3, 3, 1)):
        with pytest.raises(InsufficientData):
            msa.gauge_r_r_anova_method(RNG.normal(0, 1, shape))
    study(monkeypatch, [(1, "op1", 1, 1.0, None, None), (1, "op1", 2, 1.1, None, None)])
    assert post("/grr").status_code == 422


def test_g149_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    body = {"param_id": 1, "study_type": "GRR", "readings": [{"part_no": 1, "operator_id": "op1", "trial_no": 1, "value": 1.0}]}
    with TestClient(app) as c:
        for bad in ("op'; DROP TABLE x;--", "<script>", "a" * 60, "\n", ""):
            body["readings"][0]["operator_id"] = bad
            r = c.post("/api/v1/msa/studies", json=body, headers=QE)
            assert r.status_code == 400, (bad, r.status_code)
        body["readings"][0]["operator_id"] = "Op 1-A_2"
        assert c.post("/api/v1/msa/studies", json=body, headers=QE).status_code == 201


def test_g149_6(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    readings = [{"part_no": p, "operator_id": o, "trial_no": t, "value": 10.0 + p * 0.1 + t * 0.01} for p in (1, 2, 3) for o in ("A", "B") for t in (1, 2)]
    body = {"param_id": 1, "study_type": "GRR", "readings": readings}
    with TestClient(app) as c:
        assert c.post("/api/v1/msa/studies", json=body).status_code in (401, 403)                      # needs the quality_engineer role
        assert c.post("/api/v1/msa/studies", json=body, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        r = c.post("/api/v1/msa/studies", json=body, headers=QE)
        assert r.status_code == 201 and r.json()["data"]["study_id"] == 77 and r.json()["data"]["n_readings"] == 12
        dup = c.post("/api/v1/msa/studies", json={**body, "readings": readings + [readings[0]]}, headers=QE)
        assert dup.status_code == 400
        assert c.post("/api/v1/msa/studies", json={**body, "param_id": 999}, headers=QE).status_code == 404
        assert c.post("/api/v1/msa/studies", json={**body, "study_type": "BOGUS"}, headers=QE).status_code == 400
    assert f.msa_inserted["n_parts"] == 3 and f.msa_inserted["n_operators"] == 2 and len(f.msa_inserted["readings"]) == 12
    assert any(a["action"] == "MSA_STUDY_CREATED" for a in f.audit_log)
    import pathlib
    src = pathlib.Path("app/db/repo.py").read_text(encoding="utf-8")
    body = src[src.index("async def insert_msa_study"):]
    assert "%(" in body and 'f"INSERT' not in body and "f'INSERT" not in body


# ---------------------------------------------------------------- 150 average and range
def test_g150_1():
    y = np.array([[[10.0, 10.0], [10.0, 10.0]], [[10.0, 10.0], [10.0, 10.0]], [[10.0, 10.0], [10.0, 10.0]]]) + RNG.normal(0, 0.001, (3, 2, 2))
    y[:, 0, :] += 0.0001                                        # operator averages nearly equal: (X-diff K2)^2 < EV^2 / (n r)
    r = msa.gauge_r_r_average_and_range_method(y)
    assert r["av_clamped"] is True and r["av"] == 0.0


def test_g150_2(monkeypatch):
    with pytest.raises(BadArgument):
        msa.gauge_r_r_average_and_range_method(RNG.normal(10, 1, (3, 2, 4)))               # 4 trials: not in the K1 table
    with pytest.raises(BadArgument):
        msa.gauge_r_r_average_and_range_method(RNG.normal(10, 1, (3, 4, 2)))               # 4 operators
    with pytest.raises(BadArgument):
        msa.gauge_r_r_average_and_range_method(RNG.normal(10, 1, (11, 2, 2)))              # 11 parts
    rows = [(p + 1, f"op{o + 1}", t + 1, 10.0 + RNG.normal(0, 0.1), None, None) for p in range(3) for o in range(2) for t in range(4)]
    study(monkeypatch, rows)
    assert post("/grr", {"method": "xbar_r"}).status_code == 400
    study(monkeypatch, cube_rows()[:-1])
    assert post("/grr", {"method": "xbar_r"}).status_code == 422


def test_g150_3():
    y = np.stack([np.full((2, 2), 10.0)] * 3) + RNG.normal(0, 0.01, (3, 2, 2))
    y = y - y.mean(axis=(1, 2), keepdims=True) + 10.0
    r = msa.gauge_r_r_average_and_range_method(y, lsl=9.0, usl=11.0)
    assert r["pv"] == pytest.approx(0, abs=1e-9) and r["verdict_basis"] == "tolerance" and r["process_variation_judgement"] == "unable"


def test_g150_4():
    assert msa.MSA_K_VERSION == "v1"
    for table in (msa.K1, msa.K2, msa.K3):
        with pytest.raises(TypeError):
            table[2] = 1.0
    r = msa.gauge_r_r_average_and_range_method(RNG.normal(10, 0.1, (3, 2, 2)))
    assert r["k_constants_version"] == "v1"


# ---------------------------------------------------------------- 151 % tolerance
def test_g151_1(monkeypatch):
    r = msa.of_tolerance(0.1)
    assert r["pct_grr_tol"] is None and r["reason"] == "TOLERANCE_REQUIRED"
    with pytest.raises(BadArgument):
        msa.of_tolerance(0.1, 5.0, 5.0)
    with pytest.raises(BadArgument):
        msa.of_tolerance(0.1, 6.0, 5.0)


def test_g151_2():
    r = msa.of_tolerance(0.1, None, 10.0, process_mean=9.0)
    assert r["one_sided"] is True and r["pct_grr_tol"] == pytest.approx(100 * 3 * 0.1 / 1.0)
    assert msa.of_tolerance(0.1, None, 10.0)["reason"] == "TOLERANCE_REQUIRED"


def test_g151_3():
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(BadArgument):
            msa.of_tolerance(bad, 8.0, 12.0)


def test_g151_4(monkeypatch):
    for m in (4, 7.0, 0, -6):
        with pytest.raises(BadArgument):
            msa.of_tolerance(0.1, 8.0, 12.0, multiplier=m)
    assert msa.of_tolerance(0.1, 8.0, 12.0, multiplier=5.15)["pct_grr_tol"] == pytest.approx(100 * 5.15 * 0.1 / 4)


# ---------------------------------------------------------------- 152 bias
def bias_rows(vals, ref=10.0):
    return [(1, "op1", i + 1, v, None, ref) for i, v in enumerate(vals)]


def test_g152_1():
    r = msa.bias([10.2] * 12, 10.0)
    assert r["t"] is None and r["bias"] == pytest.approx(0.2) and "no repeatability variation observed (check resolution)" in r["note"]


def test_g152_2(monkeypatch):
    assert msa.bias(list(RNG.normal(10, 0.1, 9)), 10.0)["low_n"] is True and msa.bias(list(RNG.normal(10, 0.1, 10)), 10.0)["low_n"] is False
    with pytest.raises(InsufficientData):
        msa.bias([10.0], 10.0)
    study(monkeypatch, bias_rows([10.0]))
    assert post("/bias").status_code == 422


def test_g152_3(monkeypatch):
    for ref in (None, float("nan"), float("inf"), "x"):
        with pytest.raises(BadArgument if ref is not None else Exception):
            msa.bias([1.0, 2.0, 3.0], ref)
    study(monkeypatch, [(1, "op1", i + 1, 10.0 + i * 0.01, None, None) for i in range(12)])
    assert post("/bias").status_code == 400                                                  # no reference on the study or the request
    assert post("/bias", {"reference": "nan"}).status_code == 400
    assert post("/bias", {"reference": "inf"}).status_code == 400
    assert post("/bias", {"reference": 10.0}).status_code == 200


def test_g152_4(monkeypatch):
    v = list(10.2 + RNG.normal(0, 0.1, 25))
    study(monkeypatch, bias_rows(v))
    plain = post("/bias").json()["data"]
    lim = post("/bias", {"reference_uncertainty": 0.2}).json()["data"]
    assert plain["conclusion_limited"] is False and lim["conclusion_limited"] is True and "limited" in lim["note"]
    assert post("/bias", {"reference_uncertainty": -1}).status_code == 400


def test_g152_5(monkeypatch):
    v = [float("nan"), float("inf")] + list(10.2 + RNG.normal(0, 0.1, 20))
    study(monkeypatch, bias_rows(v))
    r = post("/bias")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 20


# ---------------------------------------------------------------- 153 linearity
def lin_rows(refs, per=10, slope=0.0, noise=0.01):
    return [(1, "op1", i * 100 + j, r + slope * (r - 10) + RNG.normal(0, noise), None, r) for i, r in enumerate(refs) for j in range(per)]


def test_g153_1(monkeypatch):
    study(monkeypatch, lin_rows([8.0, 10.0]))
    assert post("/linearity", {"process_variation": 4}).status_code == 422
    with pytest.raises(InsufficientData):
        msa.linearity([5.0] * 10, list(RNG.normal(5, 0.1, 10)), 4.0)
    r = msa.linearity(np.repeat([8.0, 9.0, 10.0, 11.0], 5), RNG.normal(0, 0.1, 20) + np.repeat([8.0, 9.0, 10.0, 11.0], 5), 4.0)
    assert r["few_references"] is True
    ok = msa.linearity(np.repeat([8.0, 9.0, 10.0, 11.0, 12.0], 5), RNG.normal(0, 0.1, 25) + np.repeat([8.0, 9.0, 10.0, 11.0, 12.0], 5), 4.0)
    assert ok["few_references"] is False


def test_g153_2():
    refs = np.repeat([8.0, 9.0, 10.0, 11.0, 12.0], 10)
    bias_curve = 0.3 * (refs - 10) ** 2 - 0.5
    r = msa.linearity(refs, refs + bias_curve + RNG.normal(0, 0.01, 50), 4.0)
    assert r["r_squared"] < 0.5 and "straight line" in r["note"]


def test_g153_3():
    refs = np.array([8.0, 9.0, 10.0, 11.0, 12.0])
    r = msa.linearity(refs, refs + np.array([0.02, 0.0, -0.01, 0.01, 0.0]), 4.0)
    assert r["averages_only"] is True and "degrees of freedom" in r["note"]


def test_g153_4(monkeypatch):
    rows = lin_rows([8.0, 9.0, 10.0, 11.0, 12.0], per=10)
    study(monkeypatch, rows[:-3] + [(1, "op1", 999, 10.0, None, None)])
    assert post("/linearity", {"process_variation": 4}).status_code == 400                    # a reading with no reference value
    study(monkeypatch, lin_rows([8.0, 9.0, 10.0, 11.0, 12.0], per=4))
    assert post("/linearity", {"process_variation": 4}).json()["data"]["low_n"] is True
    study(monkeypatch, rows)
    assert post("/linearity", {"process_variation": 4}).json()["data"]["low_n"] is False


def test_g153_5(monkeypatch):
    rows = lin_rows([8.0, 9.0, 10.0, 11.0, 12.0], per=10)
    rows[0] = rows[0][:3] + (float("nan"),) + rows[0][4:]
    rows[1] = rows[1][:3] + (float("inf"),) + rows[1][4:]
    study(monkeypatch, rows)
    r = post("/linearity", {"process_variation": 4})
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n_total"] == 48


# ---------------------------------------------------------------- 154 Type 1
def test_g154_1(monkeypatch):
    r = msa.type_1_gauge_study([10.0] * 30, 10.0, 4.0)
    assert r["cg"] is None and r["cgk"] is None and "resolution is too coarse" in r["note"]


def test_g154_2(monkeypatch):
    f = study(monkeypatch, bias_rows(list(10 + RNG.normal(0, 0.02, 10))))
    d = post("/type1").json()["data"]
    assert d["low_n"] is True
    f.parameter_overrides = {"LSL": None, "USL": None}
    r = post("/type1")
    assert r.status_code == 409 and r.json()["code"] == "TOLERANCE_REQUIRED"
    f.parameter_overrides = {"LSL": 8.0, "USL": 12.0}
    f.msa_readings = bias_rows([10.0])
    assert post("/type1").status_code == 422
    assert msa.type_1_gauge_study(list(RNG.normal(10, .02, 30)), 10.0, 4.0)["low_n"] is False


def test_g154_3():
    r = msa.type_1_gauge_study(list(10.5 + RNG.normal(0, 0.02, 30)), 10.0, 4.0)
    assert r["cgk"] < 0 and r["pass_"] is False                                                     # bias 0.5 > 0.1 T: negative, not clamped


def test_g154_4(monkeypatch):
    for k, l_ in ((0, 6), (-5, 6), (20, 0), (20, -6)):
        with pytest.raises(BadArgument):
            msa.type_1_gauge_study(list(RNG.normal(10, .02, 30)), 10.0, 4.0, k, l_)
    with pytest.raises(BadArgument):
        msa.type_1_gauge_study(list(RNG.normal(10, .02, 30)), 10.0, 4.0, 20.0, 5.0)
    assert msa.type_1_gauge_study(list(RNG.normal(10, .02, 30)), 10.0, 4.0, 20.0, 4.0)["l_sigma"] == 4.0
    assert msa.type_1_gauge_study(list(RNG.normal(10, .02, 30)), 10.0, 4.0, 20.0, 5.0, allow_other_l=True)["l_sigma"] == 5.0
    study(monkeypatch, bias_rows(list(10 + RNG.normal(0, 0.02, 30))))
    assert post("/type1", {"l_sigma": 5}).status_code == 400
    assert post("/type1", {"l_sigma": 5, "allow_other_l": "true"}).status_code == 200
    assert post("/type1", {"k_pct": 0}).status_code == 400


def test_g154_5(monkeypatch):
    study(monkeypatch, bias_rows([float("nan"), float("inf")] + list(10 + RNG.normal(0, 0.02, 30))))
    r = post("/type1")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 30


# ---------------------------------------------------------------- 155 attribute agreement
def attr_rows(n_parts=40, flip=0.05, raters=("A", "B"), trials=2, cats=(0, 1)):
    rows = []
    for p in range(n_parts):
        std = float(cats[p % len(cats)])
        for o in raters:
            for t in range(trials):
                rows.append((p + 1, o, t + 1, None, std if RNG.random() > flip else float(cats[(p + 1) % len(cats)]), std))
    return rows


def test_g155_1():
    r = msa.cohen_kappa([1, 1, 1, 1], [1, 1, 1, 1])
    assert r["kappa"] is None and "lack variety" in r["note"]
    assert msa.fleiss_kappa([[3, 0], [3, 0], [3, 0]])["fleiss_kappa"] is None


def test_g155_2(monkeypatch):
    study(monkeypatch, attr_rows(n_parts=12))
    assert post("/attribute-agreement").json()["data"]["few_parts"] is True
    study(monkeypatch, attr_rows(n_parts=40))
    assert post("/attribute-agreement").json()["data"]["few_parts"] is False


def test_g155_3():
    for t in ([[3, -1], [2, 1]], [[1.5, 1.5], [2, 1]], [[float("nan"), 3], [2, 1]]):
        with pytest.raises(BadArgument):
            msa.fleiss_kappa(t)


def test_g155_4():
    with pytest.raises(BadArgument) as e:
        msa.attribute_agreement_kappa({"A": np.array([[0, 1], [1, 0], [0, 1]]), "B": np.array([[0, 0], [0, 0], [0, 0]])})
    assert "[1" in str(e.value) or "1" in str(e.value)


def test_g155_5(monkeypatch):
    rows = attr_rows(n_parts=40, cats=(1, 2, 3), flip=0.2)
    study(monkeypatch, rows)
    plain = post("/attribute-agreement").json()["data"]
    assert plain["weights"] is None
    w = post("/attribute-agreement", {"weights": "linear"})
    assert w.status_code == 200 and w.json()["data"]["weights"] == "linear"
    assert post("/attribute-agreement", {"weights": "cubic"}).status_code == 400
    assert msa.cohen_kappa([1, 2, 3, 1, 2, 3], [1, 2, 3, 2, 2, 3], "linear")["weights"] == "linear"
    assert "weights" not in msa.cohen_kappa([1, 2, 3, 1], [1, 2, 3, 2])


# ---------------------------------------------------------------- 156 uncertainty
def unc(sources, **kw):
    with TestClient(app) as c:
        return c.post("/api/v1/calculators/uncertainty", json={"sources": sources, **kw})


def test_g156_1():
    assert unc([{"source": "cert", "type": "B", "value": 0.02}]).status_code == 400
    assert unc([{"source": "cert", "type": "B", "value": 0.02, "distribution": "normal"}]).status_code == 400
    assert unc([{"source": "cert", "type": "B", "value": 0.02, "distribution": "rectangular"}]).status_code == 200


def test_g156_2():
    d = unc([{"source": "temp", "type": "B", "value": 0.02, "distribution": "rectangular", "correlated": True},
             {"source": "cert", "type": "B", "value": 0.02, "distribution": "standard"}]).json()["data"]
    assert d["correlated_sources"] == ["temp"] and any("CORRELATED" in w for w in d["warnings"])


def test_g156_3():
    d = unc([{"source": "repeatability", "type": "A", "value": 0.1, "n": 10},
             {"source": "gauge certificate", "type": "B", "value": 0.02, "distribution": "standard", "includes_repeatability": True}]).json()["data"]
    assert any("DOUBLE_COUNTING" in w for w in d["warnings"])
    ok = unc([{"source": "repeatability", "type": "A", "value": 0.1, "n": 10}, {"source": "gauge certificate", "type": "B", "value": 0.02, "distribution": "standard"}]).json()["data"]
    assert ok["warnings"] == []


def test_g156_4():
    for bad in (-0.1,):
        assert unc([{"source": "x", "type": "B", "value": bad, "distribution": "standard"}]).status_code == 400
    with TestClient(app) as c:
        for tok in ("NaN", "Infinity"):
            r = c.post("/api/v1/calculators/uncertainty", content='{"sources": [{"source": "x", "type": "B", "value": %s, "distribution": "standard"}]}' % tok,
                       headers={"content-type": "application/json"})
            assert r.status_code == 400
    with pytest.raises(BadArgument):
        msa.measurement_uncertainty([{"source": "x", "type": "B", "value": float("inf"), "distribution": "standard"}])


def test_g156_5():
    base = [{"source": "x", "type": "B", "value": 0.1, "distribution": "standard"}]
    for k in (0, 0.5, -2):
        assert unc(base, coverage_factor=k).status_code == 400
    assert unc(base, coverage_factor=3).json()["data"]["k"] == 3
    assert unc([{"source": "x", "type": "B", "value": 0.1, "distribution": "normal", "k": 0.5}]).status_code == 400
    assert unc(base).json()["data"]["k"] == 2.0


# ---------------------------------------------------------------- 157 stability
def stab_rows(vals, ref=10.0):
    return [(i + 1, "op1", 1, v, None, ref) for i, v in enumerate(vals)]


def test_g157_1(monkeypatch):
    vals = list(10 + np.arange(30) * 0.01 + RNG.normal(0, 0.002, 30))
    study(monkeypatch, stab_rows(vals))
    d = post("/stability", method="GET").json()["data"]
    assert d["can_freeze"] is False and d["status"] in ("drifting", "signal")


def test_g157_1_freeze_route(monkeypatch):
    study(monkeypatch, stab_rows(list(10 + np.arange(30) * 0.01)))
    assert post("/stability/freeze").status_code == 401
    r = post("/stability/freeze", headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_NOT_STABLE"


def test_g157_freeze_then_master_replaced(monkeypatch):
    f = study(monkeypatch, stab_rows(list(10 + RNG.normal(0, 0.01, 25))))
    assert post("/stability/freeze", headers=QE).status_code == 201
    r = post("/stability/freeze", headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_ALREADY_FROZEN"
    assert post("/stability/master-replaced", json={"reason": "short"}, headers=QE).status_code == 400
    assert post("/stability/master-replaced", json={"reason": "master damaged and replaced"}).status_code == 401
    assert post("/stability/master-replaced", json={"reason": "master damaged and replaced"}, headers=QE).status_code == 201
    assert post("/stability/freeze", headers=QE).status_code == 201
    assert [a["action"] for a in f.audit_log].count("GAUGE_STABILITY_FROZEN") == 2 and any(a["action"] == "GAUGE_MASTER_REPLACED" for a in f.audit_log)


def test_g157_2(monkeypatch):
    study(monkeypatch, stab_rows([10.0] * 5))
    r = post("/stability/master-replaced", json={"reason": "master damaged and replaced"}, headers=QE)
    assert r.status_code == 201


def test_g157_3(monkeypatch):
    study(monkeypatch, stab_rows(list(10 + RNG.normal(0, 0.01, 12))))
    assert post("/stability", method="GET").json()["data"]["limits"]["is_trial"] is True
    study(monkeypatch, stab_rows(list(10 + RNG.normal(0, 0.01, 25))))
    assert post("/stability", method="GET").json()["data"]["limits"]["is_trial"] is False


def test_g157_4(monkeypatch):
    study(monkeypatch, stab_rows([10.0] * 25))
    r = post("/stability", method="GET")
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    with pytest.raises(ZeroVariance):
        msa.gauge_stability([5.0] * 25)


def test_g157_5(monkeypatch):
    rows = stab_rows(list(10 + RNG.normal(0, 0.01, 15)))
    rows += [(16 + i, "op1", 1, 20 + RNG.normal(0, 0.01), None, 20.0) for i in range(5)]
    study(monkeypatch, rows)
    r = post("/stability", method="GET")
    assert r.status_code == 400 and "master" in r.json()["detail"]
    study(monkeypatch, stab_rows([float("nan"), float("inf")] + list(10 + RNG.normal(0, 0.01, 25))))
    ok = post("/stability", method="GET")
    assert ok.status_code == 200 and ok.json()["meta"]["n_null"] == 2 and len(ok.json()["data"]["points"]) == 25
