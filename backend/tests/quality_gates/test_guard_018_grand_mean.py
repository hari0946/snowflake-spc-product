"""Guardrails item 18: Weighted grand mean. One test per guardrail: test_g18_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput
from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.test_xbar_r import SAMPLE_B, frozen_series

URL = "/api/v1/parameters/1/stats/grand-mean"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def test_g18_1(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        basic_stats.weighted_grand_mean([])
    assert e.value.extra["n_found"] == 0
    with pytest.raises(InsufficientData):
        basic_stats.weighted_grand_mean_of_summaries([], [])
    FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "subgroup_size": 3})
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


def test_g18_2():
    for bad in (0, -3, 2.5, None, "4", float("nan")):
        with pytest.raises(InvalidInput) as e:
            basic_stats.weighted_grand_mean_of_summaries([10.0, 12.0], [5, bad])
        assert e.value.status_code == 400 and e.value.extra["index"] == 1, bad
    ok = basic_stats.weighted_grand_mean_of_summaries([10.0, 12.0], [1, 3])
    assert ok.grand_mean == (10.0 * 1 + 12.0 * 3) / 4 and ok.n_total == 4


def test_g18_3():
    r = basic_stats.weighted_grand_mean_of_summaries([10.0, float("nan"), 14.0, float("inf")], [2, 50, 2, 9])
    assert r.n_subgroups_dropped == 2 and r.k == 2 and r.n_total == 4           # the NaN subgroup's 50 readings leave with it
    assert r.grand_mean == 12.0 and np.isfinite(r.grand_mean)
    with pytest.raises(InsufficientData):
        basic_stats.weighted_grand_mean_of_summaries([float("nan")], [5])


def test_g18_4(monkeypatch):
    base = frozen_series(monkeypatch, SAMPLE_B)
    later = frozen_series(monkeypatch, list(SAMPLE_B) + [17, 18, 16, 17, 18, 12, 11, 12, 13, 11])   # Phase II subgroups added
    assert later["limits"][0]["cl"] == base["limits"][0]["cl"] == 13.5            # the frozen centre line does not move
    assert later["limits"][0]["ucl"] == base["limits"][0]["ucl"] and later["limits"][0]["lcl"] == base["limits"][0]["lcl"]
    assert len(later["points"]) == len(base["points"]) + 2
