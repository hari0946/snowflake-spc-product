import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc import constants
from app.spc.sigma import estimate_sigma
from app.spc.subgroups import MethodNotApplicable, d2_n, sigma_estimates
from tests.fakes import FakeRepo, measurements_frame
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_B_2D
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/sigma"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
B_GROUPS = list(SAMPLE_B_2D)


def by(result):
    return {e.method: e for e in result.estimates}


# ---- the TEST line ----

def test_sample_b_n5():
    r = by(sigma_estimates(SAMPLE_B, B_GROUPS, "all"))
    assert_close(r["rbar"].sigma, 4 / 2.3259, TOL)
    assert_close(r["rbar"].sigma, 1.7197, TOL)
    assert_close(r["sbar"].sigma, 1.5811 / 0.9400, TOL)
    assert_close(r["sbar"].sigma, 1.6821, TOL)
    assert_close(r["pooled"].sigma, 1.5811 / constants.c4_exact(17), TOL)
    assert_close(r["pooled"].sigma, 1.6060, TOL)
    assert_close(r["overall"].sigma, 1.8496, TOL)
    assert_close(r["overall"].sigma, float(np.std(SAMPLE_B, ddof=1)), 1e-12)


def test_sample_a_individuals():
    r = by(sigma_estimates(SAMPLE_A, None, "all"))
    assert_close(r["mr"].sigma, 2.5556 / 1.128379, TOL)
    assert_close(r["mr"].sigma, 2.2648, TOL)
    assert abs(r["mr"].sigma - 2.2656) > 5e-4                  # the rounded d2 = 1.128 would give 2.2656: not allowed
    assert_close(r["overall"].sigma, 1.5811, TOL)
    assert_close(d2_n(2), 1.128379, 1e-6)


# ---- kinds, df, ratio ----

def test_kinds_and_nominal_df():
    r = by(sigma_estimates(SAMPLE_B, B_GROUPS, "all"))
    assert [(m, r[m].kind) for m in ("rbar", "sbar", "mr", "pooled", "overall")] == [
        ("rbar", "within"), ("sbar", "within"), ("mr", "within"), ("pooled", "within"), ("overall", "overall")]
    assert (r["rbar"].df, r["sbar"].df, r["pooled"].df, r["mr"].df, r["overall"].df) == (16.0, 16.0, 16.0, 19.0, 19.0)
    assert all(e.reason_code is None for e in r.values())


def test_overall_over_within_uses_rbar_for_small_n_sbar_for_large_n():
    res = sigma_estimates(SAMPLE_B, B_GROUPS, "all")                   # n = 5 -> rbar
    assert_close(res.overall_over_within, 1.8496 / 1.7197, 1e-3)
    rng = np.random.default_rng(1)
    big = [rng.normal(size=10) for _ in range(8)]                       # n = 10 -> sbar
    res = sigma_estimates(np.concatenate(big), big, "all")
    sb, ov = by(res)["sbar"].sigma, by(res)["overall"].sigma
    assert_close(res.overall_over_within, ov / sb, 1e-12)
    small = [rng.normal(size=8) for _ in range(5)]                      # n = 8 is still rbar
    assert_close(sigma_estimates(np.concatenate(small), small, "all").overall_over_within,
                 by(sigma_estimates(np.concatenate(small), small, "all"))["overall"].sigma /
                 by(sigma_estimates(np.concatenate(small), small, "all"))["rbar"].sigma, 1e-12)


def test_overall_over_within_for_unequal_sizes_and_for_individuals():
    groups = [np.array([1.0, 2.0, 4.0]), np.array([2.0, 3.0, 4.0, 6.0, 9.0]), np.array([5.0, 6.0])]
    r = sigma_estimates(np.concatenate(groups), groups, "all")
    assert_close(r.overall_over_within, by(r)["overall"].sigma / by(r)["pooled"].sigma, 1e-12)
    r = sigma_estimates(SAMPLE_A, None, "all")                           # no subgroups -> mr
    assert_close(r.overall_over_within, 1.5811 / 2.2648, TOL)
    ones = [np.array([v]) for v in SAMPLE_A]                             # subgroups of one reading -> mr
    assert_close(sigma_estimates(SAMPLE_A, ones, "all").overall_over_within, 1.5811 / 2.2648, TOL)


def test_ratio_is_only_for_all():
    for m in ("rbar", "sbar", "mr", "pooled", "overall"):
        assert sigma_estimates(SAMPLE_B, B_GROUPS, m).overall_over_within is None


def test_ratio_is_none_when_the_within_estimate_is_zero_or_missing():
    flat = [np.array([5.0, 5.0, 5.0])] * 3
    r = sigma_estimates(np.full(9, 5.0), flat, "all")
    assert by(r)["rbar"].sigma == 0.0 and r.overall_over_within is None


# ---- reasons ----

def test_unequal_sizes_give_unequal_n_for_rbar_and_sbar_and_pooled_still_works():
    groups = [np.array([1.0, 2.0, 4.0]), np.array([2.0, 3.0, 4.0, 6.0, 9.0])]
    r = by(sigma_estimates(np.concatenate(groups), groups, "all"))
    for m in ("rbar", "sbar"):
        assert r[m].sigma is None and r[m].reason_code == "UNEQUAL_N" and r[m].df == 0.0
    assert r["pooled"].sigma is not None and r["pooled"].reason_code is None
    single = sigma_estimates(np.concatenate(groups), groups, "rbar").estimates[0]        # a single method: still 200-style result
    assert single.sigma is None and single.reason_code == "UNEQUAL_N"


def test_zero_spread_gives_sigma_zero_with_zero_variance():
    flat = [np.array([5.0, 5.0, 5.0])] * 4
    r = by(sigma_estimates(np.full(12, 5.0), flat, "all"))
    for m in ("rbar", "sbar", "mr", "pooled", "overall"):
        assert r[m].sigma == 0.0 and r[m].reason_code == "ZERO_VARIANCE", m


def test_all_lists_every_method_with_not_applicable_reasons():
    r = by(sigma_estimates(SAMPLE_A, None, "all"))
    for m in ("rbar", "sbar", "pooled"):
        assert r[m].sigma is None and r[m].reason_code == "NOT_APPLICABLE" and r[m].df == 0.0
    ones = [np.array([v]) for v in SAMPLE_A]
    r = by(sigma_estimates(SAMPLE_A, ones, "all"))
    assert r["rbar"].reason_code == "NOT_APPLICABLE" and r["sbar"].reason_code == "NOT_APPLICABLE"
    assert r["pooled"].reason_code == "INSUFFICIENT_DATA" and r["mr"].sigma is not None
    r = by(sigma_estimates([4.0], None, "all"))
    assert r["mr"].reason_code == "INSUFFICIENT_DATA" and r["overall"].reason_code == "INSUFFICIENT_DATA"


def test_rbar_needs_d2_so_n_above_25_is_not_applicable_but_sbar_works():
    groups = [np.random.default_rng(i).normal(size=30) for i in range(3)]
    r = by(sigma_estimates(np.concatenate(groups), groups, "all"))
    assert r["rbar"].reason_code == "NOT_APPLICABLE" and r["sbar"].sigma is not None
    assert_close(r["sbar"].sigma, estimate_sigma(groups, "sbar"), 1e-12)


def test_a_single_method_that_does_not_fit_raises():
    with pytest.raises(MethodNotApplicable):
        sigma_estimates(SAMPLE_A, [np.array([v]) for v in SAMPLE_A], "rbar")          # rbar with n = 1
    with pytest.raises(MethodNotApplicable):
        sigma_estimates(SAMPLE_A, [np.array([v]) for v in SAMPLE_A], "sbar")
    with pytest.raises(MethodNotApplicable):
        sigma_estimates(SAMPLE_A, None, "pooled")
    with pytest.raises(MethodNotApplicable):
        sigma_estimates([4.0], None, "mr")


def test_no_readings_and_bad_arguments():
    with pytest.raises(InsufficientData) as e:
        sigma_estimates([], None, "all")
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 2)
    with pytest.raises(ValueError):
        sigma_estimates(SAMPLE_A, None, "bogus")
    with pytest.raises(ValueError):
        sigma_estimates([1.0, float("nan")], None, "overall")


# ---- one definition everywhere ----

def test_sigma_estimates_agrees_with_estimate_sigma_for_every_method():
    r = by(sigma_estimates(SAMPLE_B, B_GROUPS, "all"))
    for m, data in (("rbar", B_GROUPS), ("sbar", B_GROUPS), ("pooled", B_GROUPS), ("mr", SAMPLE_B), ("overall", SAMPLE_B)):
        assert r[m].sigma == estimate_sigma(data, m)


def test_estimate_sigma_pooled_includes_the_c4_correction_and_sbar_works_for_any_n():
    groups = [np.array([1.0, 2.0, 4.0]), np.array([2.0, 3.0, 4.0, 6.0, 9.0])]
    nu = 2 + 4
    ss = sum(float(np.sum((g - g.mean()) ** 2)) for g in groups)
    assert_close(estimate_sigma(groups, "pooled"), math.sqrt(ss / nu) / constants.c4_exact(nu + 1), 1e-12)
    big = [np.random.default_rng(7).normal(size=40) for _ in range(3)]
    assert_close(estimate_sigma(big, "sbar"), float(np.mean([g.std(ddof=1) for g in big])) / constants.c4_exact(40), 1e-12)


# ---- route ----

def get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        merged = {**Q, "method": "all", "subgroup_size": 5, **(params or {})}
        return c.get(URL, params={k: v for k, v in merged.items() if v is not None})


def test_route_all_for_sample_b(monkeypatch):
    r = get(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"estimates", "overall_over_within"}
    est = {e["method"]: e for e in d["estimates"]}
    assert [e["method"] for e in d["estimates"]] == ["rbar", "sbar", "mr", "pooled", "overall"]
    assert set(est["rbar"]) == {"method", "kind", "sigma", "df", "reason_code", "hint"}
    assert_close(est["rbar"]["sigma"], 1.7197, TOL)
    assert_close(est["sbar"]["sigma"], 1.6821, TOL)
    assert_close(est["pooled"]["sigma"], 1.6060, TOL)
    assert_close(est["overall"]["sigma"], 1.8496, TOL)
    assert est["overall"]["kind"] == "overall" and est["rbar"]["kind"] == "within" and est["rbar"]["df"] == 16
    assert_close(d["overall_over_within"], 1.8496 / 1.7197, 1e-3)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (20, 0, 0)


def test_route_mr_and_overall_need_no_subgroup_arguments(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, {"method": "mr", "subgroup_size": None}).json()["data"]
    assert_close(d["estimates"][0]["sigma"], 2.2648, TOL) and d["overall_over_within"] is None
    d = get(monkeypatch, SAMPLE_A, {"method": "overall", "subgroup_size": None}).json()["data"]
    assert_close(d["estimates"][0]["sigma"], 1.5811, TOL)


@pytest.mark.parametrize("method", ["rbar", "sbar", "pooled"])
def test_route_single_subgroup_method(monkeypatch, method):
    d = get(monkeypatch, SAMPLE_B, {"method": method}).json()["data"]
    assert [e["method"] for e in d["estimates"]] == [method] and d["estimates"][0]["sigma"] is not None


def test_route_unequal_sizes_with_rbar_is_200_with_unequal_n(monkeypatch):
    r = get(monkeypatch, list(SAMPLE_B) + [3.0, 4.0], {"method": "rbar"})              # a short last subgroup of 2
    e = r.json()["data"]["estimates"][0]
    assert r.status_code == 200 and e["sigma"] is None and e["reason_code"] == "UNEQUAL_N"
    pooled = get(monkeypatch, list(SAMPLE_B) + [3.0, 4.0], {"method": "pooled"}).json()["data"]["estimates"][0]
    assert pooled["sigma"] is not None


def test_route_all_with_unequal_sizes_lists_reasons_and_uses_pooled_as_within(monkeypatch):
    d = get(monkeypatch, list(SAMPLE_B) + [3.0, 4.0]).json()["data"]
    est = {e["method"]: e for e in d["estimates"]}
    assert est["rbar"]["reason_code"] == "UNEQUAL_N" and est["sbar"]["reason_code"] == "UNEQUAL_N"
    assert_close(d["overall_over_within"], est["overall"]["sigma"] / est["pooled"]["sigma"], 1e-12)


def test_route_zero_spread(monkeypatch):
    d = get(monkeypatch, [5.0] * 10, {"subgroup_size": 5}).json()["data"]
    assert all(e["sigma"] == 0.0 and e["reason_code"] == "ZERO_VARIANCE" for e in d["estimates"]) and d["overall_over_within"] is None


def test_route_400_when_a_single_method_does_not_fit(monkeypatch):
    r = get(monkeypatch, SAMPLE_A, {"method": "rbar", "subgroup_size": 1})            # subgroups of one reading
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and "rbar" in r.json()["detail"]
    assert get(monkeypatch, [4.0], {"method": "mr", "subgroup_size": None}).status_code == 400
    assert get(monkeypatch, [4.0], {"method": "pooled", "subgroup_size": 5}).status_code == 400          # no subgroup of 2+


def test_route_all_with_subgroups_of_one_still_lists_everything(monkeypatch):
    d = get(monkeypatch, SAMPLE_A, {"subgroup_size": 1}).json()["data"]
    est = {e["method"]: e for e in d["estimates"]}
    assert est["rbar"]["reason_code"] == "NOT_APPLICABLE" and est["mr"]["sigma"] is not None
    assert_close(d["overall_over_within"], 1.5811 / 2.2648, TOL)


@pytest.mark.parametrize("params", [{"subgroup_size": None}, {"subgroup_seconds": 60}, {"subgroup_size": 0}])
def test_route_subgroup_methods_need_exactly_one_valid_argument(monkeypatch, params):
    for method in ("rbar", "sbar", "pooled", "all"):
        r = get(monkeypatch, SAMPLE_B, {"method": method, **params})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", (method, params)


def test_route_method_is_required_and_validated(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        assert c.get(URL, params=Q).status_code == 400
        assert c.get(URL, params={**Q, "method": "median"}).status_code == 400


def test_route_no_readings_is_422(monkeypatch):
    r = get(monkeypatch, [])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (0, 2)


def test_route_uses_recorded_subgroup_ids(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 20)
    frame = measurements_frame([float(v) for v in SAMPLE_B])
    frame["SUBGROUP_ID"] = [f"g{i // 5}" for i in range(20)]

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL, params={**Q, "method": "rbar", "subgroup_size": 7}).json()["data"]
    assert_close(d["estimates"][0]["sigma"], 1.7197, TOL) and d["estimates"][0]["df"] == 16      # the recorded size 5 wins


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "method": "mr"})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_B)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/sigma", params={**Q, "method": "mr"}).status_code == 404
        assert c.get(URL, params={**Q, "method": "mr", "from": Q["to"], "to": Q["from"]}).status_code == 400
