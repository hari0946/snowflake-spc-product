import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import range_stat, ranges_by_subgroup
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_B, SAMPLE_B_2D, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-9  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/range"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None):
    fake = FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line ----

def test_sample_a():
    g = range_stat(SAMPLE_A)
    assert (g.max, g.min) == (16.0, 11.0)
    assert_close(g.range, 5.0, TOL) and g.n == 10 and g.subgroup_id is None


def test_sample_b_subgroups_each_have_range_4():
    for row in SAMPLE_B_2D:
        assert_close(range_stat(row).range, 4.0, TOL)
    r = ranges_by_subgroup(SAMPLE_B, [f"g{i // 5}" for i in range(20)])
    assert [g.range for g in r.groups] == [4.0, 4.0, 4.0, 4.0]
    assert [g.subgroup_id for g in r.groups] == [1, 2, 3, 4] and all(g.n == 5 for g in r.groups)
    assert r.n_skipped == 0 and r.hint is None
    assert [(g.min, g.max) for g in r.groups] == [(11, 15), (12, 16), (10, 14), (13, 17)]


def test_boundary_identical_readings_give_zero():
    g = range_stat([7, 7, 7])
    assert_close(g.range, 0.0, TOL) and (g.min, g.max) == (7.0, 7.0)


# ---- edge cases ----

def test_range_is_never_negative_and_unrounded():
    rng = np.random.default_rng(8)
    for _ in range(50):
        assert range_stat(rng.normal(size=int(rng.integers(2, 12)))).range >= 0
    assert abs(range_stat([0.1, 0.3]).range - 0.2) <= 1e-12   # not rounded (quality gate 4.4)


def test_range_needs_two_readings():
    for v, found in (([], 0), ([5.0], 1)):
        with pytest.raises(InsufficientData) as e:
            range_stat(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 2)
    with pytest.raises(ValueError):
        range_stat([1.0, float("nan")])


def test_single_reading_subgroups_are_skipped_but_keep_their_number():
    r = ranges_by_subgroup([1, 5, 9, 2, 4], ["a", "a", "b", "c", "c"])
    assert [(g.subgroup_id, g.range) for g in r.groups] == [(1, 4.0), (3, 2.0)]
    assert r.n_skipped == 1


def test_subgroups_are_numbered_by_first_appearance_not_by_key():
    r = ranges_by_subgroup([1, 2, 3, 4, 5, 9], ["z", "z", "a", "a", "m", "m"])
    assert [(g.subgroup_id, g.range) for g in r.groups] == [(1, 1.0), (2, 1.0), (3, 4.0)]


def test_hint_when_more_than_25_percent_of_ranges_are_zero():
    four = lambda zeros: ranges_by_subgroup(  # noqa: E731
        [5, 5, 5, 5, 5, 5, 5, 5][: 2 * zeros] + [1, 2, 3, 4, 5, 6, 7, 8][2 * zeros:],
        ["a", "a", "b", "b", "c", "c", "d", "d"])
    assert four(0).hint is None
    assert four(1).hint is None                 # exactly 25 %: not MORE than 25 %
    assert four(2).hint == "resolution too coarse"
    assert four(4).hint == "resolution too coarse"


def test_hint_uses_exact_zero_not_the_rounded_range():
    assert ranges_by_subgroup([1.0, 1.0000001, 2.0, 2.0000001], ["a", "a", "b", "b"]).hint is None


def test_existing_nothing_usable_returns_empty_groups():
    r = ranges_by_subgroup([1, 2], ["a", "b"])
    assert r.groups == [] and r.n_skipped == 2 and r.hint is None


# ---- route ----

def test_route_by_all_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, {"by": "all"})
    assert r.status_code == 200, r.text
    assert r.json()["data"] == {"groups": [{"subgroup_id": None, "n": 10, "range": 5.0, "min": 11.0, "max": 16.0,
                                            "range_not_recommended": False}],
                                "n_skipped": 0, "hint": None, "range_not_recommended": False,
                                "recommended_statistic": None}
    assert r.json()["meta"]["n_used"] == 10


def test_route_by_subgroup_size_sample_b(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_B, {"by": "subgroup", "subgroup_size": 5})
    d = r.json()["data"]
    assert [(g["subgroup_id"], g["n"], g["range"]) for g in d["groups"]] == [(1, 5, 4.0), (2, 5, 4.0), (3, 5, 4.0), (4, 5, 4.0)]
    assert d["n_skipped"] == 0 and d["hint"] is None


def test_route_by_subgroup_seconds(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_B, {"by": "subgroup", "subgroup_seconds": 300})   # readings are 1 minute apart
    assert [g["range"] for g in r.json()["data"]["groups"]] == [4.0, 4.0, 4.0, 4.0]


def test_route_short_last_subgroup_is_skipped_and_counted(monkeypatch):
    r, _ = get(monkeypatch, list(SAMPLE_B) + [3.0], {"by": "subgroup", "subgroup_size": 5})
    d = r.json()["data"]
    assert len(d["groups"]) == 4 and d["n_skipped"] == 1


def test_route_hint_when_too_many_zero_ranges(monkeypatch):
    r, _ = get(monkeypatch, [5, 5, 5, 5, 1, 2], {"by": "subgroup", "subgroup_size": 2})
    d = r.json()["data"]
    assert [g["range"] for g in d["groups"]] == [0.0, 0.0, 1.0] and d["hint"] == "resolution too coarse"


def test_route_422_cases(monkeypatch):
    r, _ = get(monkeypatch, [7.0], {"by": "all"})
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (1, 2)
    r, _ = get(monkeypatch, [], {"by": "all"})
    assert r.status_code == 422 and r.json()["n_found"] == 0
    r, _ = get(monkeypatch, SAMPLE_E, {"by": "subgroup", "subgroup_size": 1})      # every subgroup has one reading
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 2
    r, _ = get(monkeypatch, [], {"by": "subgroup", "subgroup_size": 3})
    assert r.status_code == 422 and r.json()["n_found"] == 0


@pytest.mark.parametrize("params", [
    {},                                                                  # by missing
    {"by": "weekly"},                                                    # by invalid
    {"by": "subgroup"},                                                  # no size or seconds
    {"by": "subgroup", "subgroup_size": 5, "subgroup_seconds": 60},      # both
    {"by": "subgroup", "subgroup_size": 0},
    {"by": "subgroup", "subgroup_seconds": -5},
])
def test_route_bad_arguments_are_400(monkeypatch, params):
    r, _ = get(monkeypatch, SAMPLE_A, params)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_subgroup_arguments_are_ignored_for_by_all(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, {"by": "all", "subgroup_size": 5})
    assert r.status_code == 200 and r.json()["data"]["groups"][0]["n"] == 10


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "by": "all"})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_unknown_parameter_and_window(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/range", params={**Q, "by": "all"}).status_code == 404
        assert c.get(URL, params={**Q, "by": "all", "from": Q["to"], "to": Q["from"]}).status_code == 400
