import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy.stats import norm

from app.errors import InsufficientData
from app.main import app
from app.models.basic_stats import RunChartOut
from app.spc.charts_variables import _runs_pmf, run_chart
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close

PARAMS = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def test_sample_a():
    r = run_chart(SAMPLE_A)
    assert r.median == 13.5 and r.sides == [-1, 1, -1, 1, -1, 1, -1, 1, 1, -1]
    assert (r.n_above, r.n_below, r.n_on_median, r.runs, r.longest_run) == (5, 5, 0, 9, 2)
    assert_close(r.expected_runs, 6.0)
    assert_close(2 * 25 * (50 - 10) / (100 * 9), 2.2222)
    assert_close(r.z, 2.0125)
    assert_close(r.p_value, 0.0794) and r.p_method == "exact"
    assert_close(2 * norm.sf(abs(r.z)), 0.0442)                                  # the normal approximation, for reference
    assert r.verdict is None and r.verdict_reason == "too few readings to judge"     # 10 < 20 readings


def test_boundary_1_to_6():
    r = run_chart([1, 2, 3, 4, 5, 6])
    assert r.runs == 2 and r.expected_runs == 4.0 and r.longest_run == 3 and r.sides == [-1, -1, -1, 1, 1, 1]
    assert r.p_value == pytest.approx(2 * 2 / 20)                                  # P(R <= 2) = 2/20, doubled


def test_ties_on_the_median_are_omitted_and_counted():
    r = run_chart([1, 5, 3, 5, 1, 5, 1])                                          # median 3; the 3 is on it
    assert r.median == 3 and r.sides == [-1, 1, 0, 1, -1, 1, -1]
    assert r.n_on_median == 1 and r.runs == 5 and r.longest_run == 2             # the two 5s either side of the tie join one run


def test_all_equal_and_one_sided():
    r = run_chart([4.0] * 25)
    assert (r.runs, r.longest_run, r.n_on_median) == (0, 0, 25) and r.verdict is None and r.z is None and r.p_value is None
    assert r.verdict_reason == "all readings are equal"
    r = run_chart([1.0] * 12 + [2.0, 2.0])                                        # median 1: 2 above, 0 below
    assert r.n_below == 0 and r.z is None and r.verdict is None and "undefined" in r.verdict_reason
    with pytest.raises(InsufficientData):                                         # guardrail 53.5: a single reading off the median has no variance
        run_chart([1.0] * 12 + [2.0])
    with pytest.raises(InsufficientData):
        run_chart([])


def test_exact_distribution_sums_to_one_and_matches_enumeration():
    for n1, n2 in ((5, 5), (3, 7), (1, 9), (20, 20)):
        assert sum(_runs_pmf(n1, n2).values()) == pytest.approx(1.0)
    import itertools
    n1, n2 = 4, 3
    counts = {}
    for pos in itertools.combinations(range(n1 + n2), n1):
        seq = [1 if i in pos else -1 for i in range(n1 + n2)]
        r = 1 + sum(a != b for a, b in zip(seq, seq[1:]))
        counts[r] = counts.get(r, 0) + 1
    pmf = _runs_pmf(n1, n2)
    assert {r: c / sum(counts.values()) for r, c in counts.items()} == pytest.approx(pmf)


def test_verdicts_with_20_or_more_readings():
    alt = [1.0, 2.0] * 15                                                          # perfectly alternating: far too many runs
    assert run_chart(alt).verdict == "too_many_runs"
    step = [1.0] * 15 + [2.0] * 15                                                 # one shift: far too few runs
    assert run_chart(step).verdict == "too_few_runs"
    rng = np.random.default_rng(8)
    r = run_chart(rng.normal(0, 1, 40))
    assert r.verdict == "random" and r.p_method == "exact"                         # n1 = n2 = 20: still exact
    r = run_chart(rng.normal(0, 1, 60))
    assert r.p_method == "normal" and r.verdict in ("random", "too_few_runs", "too_many_runs")
    assert_close(r.p_value, 2 * norm.sf(abs(r.z)), 1e-12)


def test_route(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        resp = c.get("/api/v1/parameters/1/run-chart", params=PARAMS)
        assert c.get("/api/v1/parameters/2/run-chart", params=PARAMS).status_code == 404
        assert c.get("/api/v1/parameters/1/run-chart", params={**PARAMS, "to": PARAMS["from"]}).status_code == 400
        assert c.get("/api/v1/parameters/1/run-chart", params={k: v for k, v in PARAMS.items() if k != "product_id"}).status_code == 400
    assert resp.status_code == 200, resp.text
    d = resp.json()["data"]
    Draft202012Validator(RunChartOut.model_json_schema()).validate(d)
    assert d["median"] == 13.5 and [p["side"] for p in d["points"]] == [-1, 1, -1, 1, -1, 1, -1, 1, 1, -1]
    assert d["points"][0]["measurement_id"] == 1000 and d["runs"] == 9 and d["expected_runs"] == 6.0
    assert_close(d["z"], 2.0125)
    assert_close(d["p_value"], 0.0794)
    assert d["p_method"] == "exact" and d["verdict"] is None and d["verdict_reason"] == "too few readings to judge"
    assert resp.json()["meta"]["n_used"] == 10


def test_route_no_readings_is_422(monkeypatch):
    FakeRepo(monkeypatch, values=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/run-chart", params=PARAMS)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
