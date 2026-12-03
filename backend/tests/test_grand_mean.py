import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import weighted_grand_mean
from tests.fakes import FakeRepo, measurements_frame
from tests.fixtures import SAMPLE_B, SAMPLE_B_2D
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/grand-mean"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}

# Sizes 3, 5, 2 with means 10, 12, 14
UNEQUAL = [[9, 10, 11], [10, 11, 12, 13, 14], [13, 15]]


# ---- pure function: the TEST line ----

def test_sizes_3_5_2_means_10_12_14():
    assert [len(g) for g in UNEQUAL] == [3, 5, 2] and [float(np.mean(g)) for g in UNEQUAL] == [10.0, 12.0, 14.0]
    assert 3 * 10 + 5 * 12 + 2 * 14 == 118
    r = weighted_grand_mean(UNEQUAL)
    assert r.k == 3 and r.n_total == 10
    assert_close(r.grand_mean, 11.8, TOL)
    assert_close(r.unweighted_mean_of_means, 12.0, TOL)


def test_boundary_equal_sizes_sample_b():
    r = weighted_grand_mean(SAMPLE_B_2D)
    assert r.k == 4 and r.n_total == 20
    assert_close(r.grand_mean, 13.5, TOL)
    assert_close(r.unweighted_mean_of_means, 13.5, TOL)


# ---- the method ----

def test_equals_the_mean_of_all_individual_readings():
    rng = np.random.default_rng(2)
    groups = [rng.normal(size=int(rng.integers(1, 9))) for _ in range(12)]
    assert_close(weighted_grand_mean(groups).grand_mean, float(np.mean(np.concatenate(groups))), 1e-12)


def test_weighted_differs_from_unweighted_when_sizes_differ():
    r = weighted_grand_mean(UNEQUAL)
    assert r.grand_mean != r.unweighted_mean_of_means


def test_subgroups_of_size_one_are_included():
    r = weighted_grand_mean([[10], [20, 30]])
    assert r.k == 2 and r.n_total == 3
    assert_close(r.grand_mean, 20.0, TOL)
    assert_close(r.unweighted_mean_of_means, (10 + 25) / 2, TOL)


def test_single_subgroup():
    r = weighted_grand_mean([[1.0, 2.0, 6.0]])
    assert r.k == 1
    assert_close(r.grand_mean, 3.0, TOL)
    assert_close(r.unweighted_mean_of_means, 3.0, TOL)


def test_large_offset_small_spread():
    r = weighted_grand_mean([1_000_000.0 + np.array([0.0, 0.002]), 1_000_000.0 + np.array([0.001])])
    assert_close(r.grand_mean, 1_000_000.001, 1e-6)


def test_n_total_zero_is_insufficient():
    for groups in ([], [[]], [np.array([])]):
        with pytest.raises(InsufficientData) as e:
            weighted_grand_mean(groups)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        weighted_grand_mean([[1.0, float("nan")]])


# ---- route ----

def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        merged = {**Q, "subgroup_size": 5, **(params or {})}
        return c.get(URL, params={k: v for k, v in merged.items() if v is not None})


def test_route_equal_subgroups_sample_b(monkeypatch):
    r = get(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"k": 4, "n_total": 20, "grand_mean": 13.5, "unweighted_mean_of_means": 13.5, "n_subgroups_dropped": 0}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (20, 0, 0)


def test_route_unequal_subgroups_from_existing_subgroup_ids(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 10)
    frame = measurements_frame([float(v) for g in UNEQUAL for v in g])
    frame["SUBGROUP_ID"] = [f"g{i}" for i, g in enumerate(UNEQUAL) for _ in g]

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL, params={**Q, "subgroup_size": 5}).json()["data"]
    assert d["k"] == 3 and d["n_total"] == 10
    assert_close(d["grand_mean"], 11.8, TOL)
    assert_close(d["unweighted_mean_of_means"], 12.0, TOL)


def test_route_short_last_subgroup_is_included(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_B) + [3.0]).json()["data"]            # a 5th subgroup of one reading
    assert d["k"] == 5 and d["n_total"] == 21
    assert_close(d["grand_mean"], (270 + 3) / 21, TOL)


def test_route_subgroup_seconds(monkeypatch):
    d = get(monkeypatch, SAMPLE_B, {"subgroup_seconds": 300, "subgroup_size": None}).json()["data"]
    assert (d["k"], d["n_total"], d["grand_mean"]) == (4, 20, 13.5)


def test_route_no_readings_is_422(monkeypatch):
    r = get(monkeypatch, [])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (0, 1)


@pytest.mark.parametrize("params", [{"subgroup_size": None}, {"subgroup_seconds": 60}, {"subgroup_size": 0}])
def test_route_needs_exactly_one_valid_subgroup_argument(monkeypatch, params):
    r = get(monkeypatch, SAMPLE_B, params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "subgroup_size": 5})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/grand-mean", params={**Q, "subgroup_size": 5}).status_code == 404
        assert c.get(URL, params={**Q, "subgroup_size": 5, "from": Q["to"], "to": Q["from"]}).status_code == 400
