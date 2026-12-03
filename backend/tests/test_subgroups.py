import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.errors import InsufficientData
from app.main import app
from app.spc.subgroups import (BREAK_EVENT_TYPES, is_break_event, normalise_event_type, recorded_subgroups,
                               sequential_subgroups)
from tests.fakes import FakeRepo, measurements_frame

URL = "/api/v1/parameters/1/subgroups"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
T0 = pd.Timestamp("2026-01-01 00:00:00")


def stream(n_readings, first_id=1000):
    """Readings 1..N at one-minute spacing; value = its position (1-based), id = first_id + index."""
    ids = list(range(first_id, first_id + n_readings))
    times = [T0 + pd.Timedelta(minutes=i) for i in range(n_readings)]
    return ids, times, [float(i + 1) for i in range(n_readings)]


# ---- pure function: the TEST line (exact integer assertions) ----

def test_n23_size5():
    ids, times, vals = stream(23)
    r = sequential_subgroups(ids, times, vals, 5)
    assert (r.subgroup_size, r.source, r.k, r.n_readings, r.n_leftover) == (5, "derived", 4, 23, 3)
    assert [s.values for s in r.subgroups] == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]
    assert [s.key for s in r.subgroups] == [1, 2, 3, 4]
    assert r.leftover_measurement_ids == [1020, 1021, 1022]                 # readings 21-23: the newest
    assert (r.n_partial_discarded, r.n_readings_discarded) == (0, 0)
    assert r.k == 23 // 5 and r.n_leftover == 23 - r.k * 5


def test_boundary_n4_size5_is_insufficient():
    ids, times, vals = stream(4)
    with pytest.raises(InsufficientData) as e:
        sequential_subgroups(ids, times, vals, 5)
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (4, 5)


def test_boundary_n20_size5_has_no_leftover():
    ids, times, vals = stream(20)
    r = sequential_subgroups(ids, times, vals, 5)
    assert (r.k, r.n_leftover, r.leftover_measurement_ids) == (4, 0, [])


# ---- the method ----

@pytest.mark.parametrize("n_readings,size", [(6, 2), (7, 2), (10, 3), (100, 7), (5, 5), (13, 13)])
def test_k_leftover_and_membership_hold_for_any_n(n_readings, size):
    ids, times, vals = stream(n_readings)
    r = sequential_subgroups(ids, times, vals, size)
    assert r.k == n_readings // size and r.n_leftover == n_readings - r.k * size
    for j, s in enumerate(r.subgroups, start=1):
        assert s.values == [float(v) for v in range((j - 1) * size + 1, j * size + 1)]     # readings (j-1)n+1 .. jn
        assert s.start_at == (T0 + pd.Timedelta(minutes=(j - 1) * size)).to_pydatetime()
        assert s.end_at == (T0 + pd.Timedelta(minutes=j * size - 1)).to_pydatetime()
    assert r.leftover_measurement_ids == ids[r.k * size:]


def test_the_leftover_is_always_the_newest_readings():
    ids, times, vals = stream(8)
    r = sequential_subgroups(ids, times, vals, 3)
    assert r.leftover_measurement_ids == [1006, 1007] and r.subgroups[-1].values == [4.0, 5.0, 6.0]


def test_every_reading_is_either_used_discarded_or_leftover():
    ids, times, vals = stream(37)
    breaks = [T0 + pd.Timedelta(minutes=11, seconds=30), T0 + pd.Timedelta(minutes=25, seconds=30)]
    r = sequential_subgroups(ids, times, vals, 4, breaks)
    assert r.k * 4 + r.n_readings_discarded + r.n_leftover == r.n_readings == 37


@pytest.mark.parametrize("bad", [1, 0, -3, 2.5, True])
def test_n_below_two_or_not_an_integer_is_rejected(bad):
    ids, times, vals = stream(10)
    with pytest.raises(ValueError):
        sequential_subgroups(ids, times, vals, bad)


def test_mismatched_or_non_finite_input_is_rejected():
    ids, times, vals = stream(6)
    with pytest.raises(ValueError):
        sequential_subgroups(ids[:-1], times, vals, 2)
    with pytest.raises(ValueError):
        sequential_subgroups(ids, times, vals[:-1] + [float("nan")], 2)


# ---- breaks (changeover, tool change) ----

def test_a_break_never_lets_a_subgroup_cross_it():
    ids, times, vals = stream(12)
    brk = [T0 + pd.Timedelta(minutes=3, seconds=30)]                  # between reading 4 (idx 3) and reading 5 (idx 4)
    r = sequential_subgroups(ids, times, vals, 3, brk)
    # segment 1 = readings 1-4 -> subgroup [1,2,3], reading 4 discarded; segment 2 = readings 5-12 -> [5,6,7], [8,9,10], leftover 11,12
    assert [s.values for s in r.subgroups] == [[1, 2, 3], [5, 6, 7], [8, 9, 10]]
    assert [s.key for s in r.subgroups] == [1, 2, 3]
    assert (r.n_partial_discarded, r.n_readings_discarded) == (1, 1)
    assert (r.n_leftover, r.leftover_measurement_ids) == (2, [1010, 1011])


def test_break_exactly_at_a_reading_time_belongs_to_the_later_reading():
    ids, times, vals = stream(8)
    brk = [times[4]]                                                  # break at the 5th reading: it starts the new segment
    r = sequential_subgroups(ids, times, vals, 2, brk)
    assert [s.values for s in r.subgroups] == [[1, 2], [3, 4], [5, 6], [7, 8]]
    assert (r.n_partial_discarded, r.n_readings_discarded) == (0, 0)


def test_several_breaks_and_a_partial_segment_in_the_middle():
    ids, times, vals = stream(10)
    brk = [times[2] - pd.Timedelta(seconds=1), times[5] - pd.Timedelta(seconds=1)]     # segments: 1-2, 3-5, 6-10
    r = sequential_subgroups(ids, times, vals, 3, brk)
    assert [s.values for s in r.subgroups] == [[3, 4, 5], [6, 7, 8]]
    assert (r.n_partial_discarded, r.n_readings_discarded) == (1, 2)                   # readings 1-2
    assert r.leftover_measurement_ids == [1008, 1009]


def test_breaks_before_the_data_after_it_or_duplicated_change_nothing():
    ids, times, vals = stream(10)
    base = sequential_subgroups(ids, times, vals, 3)
    for brk in ([T0 - pd.Timedelta(days=1)], [times[-1] + pd.Timedelta(hours=1)], [T0 - pd.Timedelta(hours=1)] * 3, []):
        r = sequential_subgroups(ids, times, vals, 3, brk)
        assert (r.k, r.n_leftover, r.n_partial_discarded) == (base.k, base.n_leftover, 0)


def test_a_break_after_the_last_reading_does_not_discard_the_leftover():
    ids, times, vals = stream(7)
    r = sequential_subgroups(ids, times, vals, 3, [times[-1] + pd.Timedelta(minutes=5)])
    assert r.n_leftover == 1 and r.n_partial_discarded == 0


def test_breaks_that_leave_no_complete_subgroup_are_insufficient():
    ids, times, vals = stream(6)
    brk = [times[2] - pd.Timedelta(seconds=1), times[4] - pd.Timedelta(seconds=1)]     # runs of 2, 2, 2 with n = 3
    with pytest.raises(InsufficientData) as e:
        sequential_subgroups(ids, times, vals, 3, brk)
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (2, 3)           # the longest unbroken run


def test_tied_timestamps_keep_the_given_order():
    ids = [10, 20, 30, 40]
    times = [T0] * 4                                                  # the caller has ordered ties by MEASUREMENT_ID
    r = sequential_subgroups(ids, times, [1.0, 2.0, 3.0, 4.0], 2)
    assert [s.values for s in r.subgroups] == [[1, 2], [3, 4]]


@pytest.mark.parametrize("event,expected", [("changeover", True), ("CHANGEOVER", True), ("Tool change", True),
                                            ("TOOL-CHANGE", True), ("tool_change", True), (" tool  change ", True),
                                            ("maintenance", False), ("", False), (None, False)])
def test_break_event_types(event, expected):
    assert is_break_event(event) is expected
    assert BREAK_EVENT_TYPES == {"changeover", "tool_change"} and normalise_event_type("Tool change") == "tool_change"


# ---- recorded subgroups ----

def test_recorded_subgroups_are_grouped_by_id_in_order_of_first_appearance():
    ids, times, vals = stream(9)
    keys = ["b", "b", "b", "a", "a", "a", "c", "c", "c"]
    r = recorded_subgroups(ids, times, vals, keys)
    assert (r.source, r.k, r.subgroup_size, r.n_leftover, r.n_readings) == ("recorded", 3, 3, 0, 9)
    assert [s.values for s in r.subgroups] == [[1, 2, 3], [4, 5, 6], [7, 8, 9]] and [s.key for s in r.subgroups] == [1, 2, 3]


def test_recorded_size_is_the_most_common_and_unassigned_readings_are_reported():
    ids, times, vals = stream(8)
    r = recorded_subgroups(ids, times, vals, ["a", "a", "b", "b", "c", "c", "c", None])
    assert r.subgroup_size == 2 and r.k == 3
    assert (r.n_leftover, r.leftover_measurement_ids) == (1, [1007])


# ---- route ----

def event(kind, minute):
    return {"EVENT_ID": minute, "MACHINE_ID": "M1", "EVENT_TYPE": kind, "STARTED_AT": T0 + pd.Timedelta(minutes=minute, seconds=30),
            "ENDED_AT": None, "NOTE": None}


def get(monkeypatch, values, n=5, events=(), params=None):
    fake = FakeRepo(monkeypatch, values=values)
    fake.events = list(events)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "n": n, **(params or {})}), fake


def test_route_n23_size5(monkeypatch):
    r, _ = get(monkeypatch, [float(i) for i in range(1, 24)])
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert set(d) == {"subgroup_size", "source", "k", "n_readings", "n_leftover", "leftover_measurement_ids", "subgroups",
                      "n_partial_discarded", "n_readings_discarded", "n_discarded", "above_constants_table"}
    assert (d["subgroup_size"], d["source"], d["k"], d["n_readings"], d["n_leftover"]) == (5, "derived", 4, 23, 3)
    assert d["leftover_measurement_ids"] == [1020, 1021, 1022]
    assert [s["values"] for s in d["subgroups"]] == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15], [16, 17, 18, 19, 20]]
    assert d["subgroups"][0]["key"] == 1 and set(d["subgroups"][0]) == {"key", "start_at", "end_at", "values"}
    assert d["subgroups"][0]["start_at"] == "2026-01-01T00:00:00.000000Z" and d["subgroups"][0]["end_at"] == "2026-01-01T00:04:00.000000Z"
    assert (d["n_partial_discarded"], d["n_readings_discarded"]) == (0, 0)
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (23, 0, 0)


def test_route_boundaries(monkeypatch):
    r, _ = get(monkeypatch, [1.0, 2.0, 3.0, 4.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    assert (r.json()["n_found"], r.json()["n_required"]) == (4, 5)
    d = get(monkeypatch, [float(i) for i in range(1, 21)])[0].json()["data"]
    assert (d["k"], d["n_leftover"]) == (4, 0)
    assert get(monkeypatch, [], 5)[0].status_code == 422


def test_route_changeover_and_tool_change_are_breaks_other_events_are_not(monkeypatch):
    values = [float(i) for i in range(1, 13)]
    d = get(monkeypatch, values, 3, events=[event("CHANGEOVER", 3)])[0].json()["data"]
    assert [s["values"] for s in d["subgroups"]] == [[1, 2, 3], [5, 6, 7], [8, 9, 10]]
    assert (d["n_partial_discarded"], d["n_readings_discarded"], d["n_leftover"]) == (1, 1, 2)
    d = get(monkeypatch, values, 3, events=[event("Tool change", 3)])[0].json()["data"]
    assert d["n_partial_discarded"] == 1
    d = get(monkeypatch, values, 3, events=[event("maintenance", 3)])[0].json()["data"]
    assert (d["k"], d["n_partial_discarded"]) == (4, 0)


def test_route_uses_recorded_subgroups_when_the_data_has_them(monkeypatch):
    FakeRepo(monkeypatch, values=[0] * 9)
    frame = measurements_frame([float(i) for i in range(1, 10)])
    frame["SUBGROUP_ID"] = ["a"] * 4 + ["b"] * 5

    async def with_ids(param_id, from_ts, to_ts, machine_id=None, product_id=None, limit=None):
        return repo.FrameResult(frame, "q-ids")

    monkeypatch.setattr(repo, "fetch_measurements", with_ids)
    with TestClient(app) as c:
        d = c.get(URL, params={**Q, "n": 3}).json()["data"]
    assert (d["source"], d["k"], d["subgroup_size"], d["n_leftover"]) == ("recorded", 2, 4, 0)      # n is not used
    assert [s["values"] for s in d["subgroups"]] == [[1, 2, 3, 4], [5, 6, 7, 8, 9]]


@pytest.mark.parametrize("bad", [1, 0, -2, "abc", "2.5"])
def test_route_n_must_be_an_integer_of_at_least_two(monkeypatch, bad):
    r, _ = get(monkeypatch, [1.0, 2.0, 3.0], bad)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_route_n_is_required(monkeypatch):
    FakeRepo(monkeypatch, values=[1.0] * 6)
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 400 and "n" in r.json()["detail"]


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=[1.0] * 6)
    with TestClient(app) as c:
        r = c.get(URL, params={**{k: v for k, v in Q.items() if k != missing}, "n": 3})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=[1.0] * 6)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/subgroups", params={**Q, "n": 3}).status_code == 404
        assert c.get(URL, params={**Q, "n": 3, "from": Q["to"], "to": Q["from"]}).status_code == 400


def test_route_window_too_large(monkeypatch):
    import json
    FakeRepo(monkeypatch, values=[1.0] * 6)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "n": 2})
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
