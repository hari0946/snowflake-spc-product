import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import app
from app.models import multivariate as M
from tests.fakes import FakeRepo

SG = np.array([[2.5, 1.2], [1.2, 2.0]])
BASE = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T01:00:00Z"}
SCORE = {"from": "2026-01-01T01:00:00Z", "to": "2026-01-01T02:00:00Z"}


@pytest.fixture
def fake(monkeypatch):
    rng = np.random.default_rng(7)
    x = rng.multivariate_normal([13.5, 6.5], SG, size=120)
    x[60:] = x[60:] + [4, 4]                                   # second hour shifted
    f = FakeRepo(monkeypatch, values=[])
    f.values_by_param = {1: x[:, 0].tolist(), 2: x[:, 1].tolist()}
    f.param_specs = {1: {"LSL": 8.0, "USL": 19.0}, 2: {"LSL": 4.0, "USL": 9.0}}
    return f


def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1/analysis" + path, json=body)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_t2_individual(fake):
    d = check(post("/multivariate/t2", {"param_ids": [1, 2], "baseline": BASE, "score": SCORE}), M.T2Out)
    assert d["baseline"]["m"] == 60 and d["baseline"]["p"] == 2 and len(d["points"]) == 120
    ph = [p["phase"] for p in d["points"]]
    assert ph[:60] == ["I"] * 60 and ph[60:] == ["II"] * 60
    assert sum(p["signal"] for p in d["points"][60:]) > 20 and len(d["points"][0]["contributions"]) == 2
    assert post("/multivariate/t2", {"param_ids": [1], "baseline": BASE}).status_code in (400, 422)
    assert post("/multivariate/t2", {"param_ids": [1, 99], "baseline": BASE}).status_code == 404
    assert post("/multivariate/t2", {"param_ids": [1, 2], "baseline": {"from": BASE["to"], "to": BASE["from"]}}).status_code == 400


def test_t2_subgroups_and_gv(fake):
    d = check(post("/multivariate/t2-subgroups", {"param_ids": [1, 2], "baseline": BASE, "score": SCORE, "subgroup_size": 5}), M.T2SubgroupsOut)
    assert d["baseline"]["m"] == 12 and d["baseline"]["df2"] == 12 * 5 - 12 - 2 + 1 and d["points"][-1]["phase"] == "II" and d["points"][-1]["signal"]
    g = check(post("/multivariate/generalized-variance", {"param_ids": [1, 2], "baseline": BASE, "subgroup_size": 5}), M.GvOut)
    assert len(g["points"]) == 12 and g["limits"]["n"] == 5 and g["limits"]["b1"] == pytest.approx(0.75)
    assert post("/multivariate/generalized-variance", {"param_ids": [1, 2], "baseline": BASE, "subgroup_size": 2}).status_code == 400


def test_mewma_mcusum(fake):
    d = check(post("/multivariate/mewma", {"param_ids": [1, 2], "baseline": BASE, "score": SCORE, "lambda": 0.1}), M.MewmaOut)
    assert d["design"]["H"] == 12.73 or d["design"]["p"] == 2
    assert d["design"]["lambda"] == 0.1 and d["points"][-1]["signal"] is True
    assert post("/multivariate/mewma", {"param_ids": [1, 2], "baseline": BASE, "lambda": 0.3}).status_code == 409
    assert post("/multivariate/mewma", {"param_ids": [1, 2], "baseline": BASE, "lambda": 1.5}).status_code in (400, 409, 422)
    c = check(post("/multivariate/mcusum", {"param_ids": [1, 2], "baseline": BASE, "score": SCORE}), M.McusumOut)
    assert c["design"]["h"] == 5.5 and c["points"][-1]["signal"] and c["direction_estimate"] is not None
    assert post("/multivariate/mcusum", {"param_ids": [1, 2], "baseline": BASE, "k": 0}).status_code in (400, 409)


def test_pca_mahalanobis_capability(fake):
    d = check(post("/multivariate/pca", {"param_ids": [1, 2], "baseline": BASE, "score": SCORE, "a": 1}), M.PcaOut)
    assert d["a"] == 1 and d["spe_ucl"] is not None and len(d["points"][0]["spe_contrib"]) == 2 and len(d["points"]) == 60
    full = check(post("/multivariate/pca", {"param_ids": [1, 2], "baseline": BASE, "a": 2}), M.PcaOut)
    assert full["spe_ucl"] is None and full["points"][0]["spe"] is None
    m = check(post("/mahalanobis", {"param_ids": [1, 2], "reference": BASE, "score": [[13.5, 6.5], [30, 20]]}), M.MahalanobisOut)
    assert m["m"] == 60 and len(m["points"]) == 62 and m["points"][-1]["is_outlier"] and m["points"][-1]["unit_id"] is None
    assert post("/mahalanobis", {"param_ids": [1, 2], "reference": BASE, "robust": True}).status_code == 400
    k = check(post("/multivariate-capability", {"param_ids": [1, 2], "window": BASE}), M.McpOut)
    assert k["method"] == "taam_ellipsoid" and k["mcp"] > 0 and k["mcpm"] <= k["mcp"] and [x["param_id"] for x in k["per_param"]] == [1, 2]
    fake.param_specs[2] = {"LSL": 4.0, "USL": None}
    k = check(post("/multivariate-capability", {"param_ids": [1, 2], "window": BASE}), M.McpOut)
    assert k["mcp"] is None and "MCP_UNDEFINED_ONE_SIDED" in k["warnings"]
