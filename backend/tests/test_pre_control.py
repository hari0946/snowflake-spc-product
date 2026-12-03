import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InvalidInput
from app.main import app
from app.models.basic_stats import PreControlOut
from app.spc.charts_variables import pre_control_chart as pc
from tests.fakes import FakeRepo

PARAMS = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
G = [13.0] * 5                                         # five greens qualify the set-up


def two(values, **kw):
    return pc(values, 8.0, 19.0, **kw)


def test_row_example_colours():
    r = two([17.0, 20.0, 10.75, 16.25, 8.0, 19.0, 7.99, 19.01, 10.74])
    assert (r.pc_low, r.pc_high) == (10.75, 16.25) and r.one_sided is False
    assert r.colours == ["yellow", "red", "green", "green", "yellow", "yellow", "red", "red", "yellow"]
    assert r.sides == ["high", "high", None, None, "low", "high", "low", "high", "low"]


def decide(values):
    return [d for _, d in two(G + values).decisions[5:]]


def test_running_pairs():
    assert decide([17.0, 16.8]) == ["adjust"]                                   # two yellows, same (high) side
    assert decide([17.0, 10.0]) == ["stop_variation"]                           # opposite sides
    assert decide([13.0, 17.0]) == ["continue"]                                 # green + yellow
    assert decide([13.0, 14.0]) == ["continue"]
    assert decide([13.0, 20.0]) == ["stop_red"]
    assert decide([20.0]) == ["stop_red"]                                       # a red stops at once, before the pair is complete
    assert decide([13.0]) == []                                                 # an unfinished pair has no decision
    assert decide([13.0, 14.0, 17.0, 16.8, 13.0, 13.0]) == ["continue", "adjust", "qualifying", "qualifying"]   # adjust sends it back to qualification


def test_qualification_streak():
    r = two([13.0, 13.0, 13.0, 13.0])
    assert [d for _, d in r.decisions] == ["qualifying"] * 4
    assert [d for _, d in two(G).decisions] == ["qualifying"] * 4 + ["qualified"]
    r = two([13.0, 13.0, 17.0, 13.0, 13.0, 13.0, 13.0, 13.0])                   # the yellow restarts the streak
    assert [d for _, d in r.decisions] == ["qualifying"] * 7 + ["qualified"] and r.decisions[-1][0] == 7
    r = two([13.0, 20.0, 13.0, 13.0, 13.0, 13.0, 13.0])
    assert [d for _, d in r.decisions] == ["qualifying", "stop_red", "qualifying", "qualifying", "qualifying", "qualifying", "qualified"]
    # after a stop the process qualifies again
    r = two(G + [20.0] + [13.0] * 5 + [13.0, 17.0])
    assert [d for _, d in r.decisions] == ["qualifying"] * 4 + ["qualified", "stop_red"] + ["qualifying"] * 4 + ["qualified", "continue"]


def test_one_sided():
    r = pc([11.0, 14.0, 15.0, 17.0, 20.0, 5.0], None, 20.0, 10.0)               # USL only: line at 10 + 10/2 = 15
    assert (r.pc_low, r.pc_high, r.one_sided) == (None, 15.0, True)
    assert r.colours == ["green", "green", "green", "yellow", "yellow", "green"] and r.sides[3] == "high"
    r = pc([9.0, 8.0, 7.9, 11.0, 5.0], 5.0, None, 10.0)                         # LSL only: line at 5 + 5/2 = 7.5
    assert (r.pc_low, r.pc_high) == (7.5, None)
    assert r.colours == ["green", "green", "green", "green", "yellow"] and r.sides[4] == "low"
    assert pc([7.4, 4.9], 5.0, None, 10.0).colours == ["yellow", "red"]


def test_errors():
    with pytest.raises(InvalidInput):
        pc([1.0], 10.0, 10.0)
    with pytest.raises(InvalidInput):
        pc([1.0], 12.0, 10.0)
    with pytest.raises(ValueError):
        pc([1.0], None, 10.0)                                                   # one-sided without a target


def route(monkeypatch, values, **override):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = override
    with TestClient(app) as c:
        return c.get("/api/v1/parameters/1/pre-control", params=PARAMS)


def test_route(monkeypatch):
    r = route(monkeypatch, [13.0] * 5 + [17.0, 16.8], LSL=8.0, USL=19.0, TARGET=None)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(PreControlOut.model_json_schema()).validate(d)
    assert (d["lsl"], d["usl"], d["pc_low"], d["pc_high"], d["one_sided"]) == (8.0, 19.0, 10.75, 16.25, False)
    assert [p["colour"] for p in d["points"]] == ["green"] * 5 + ["yellow", "yellow"] and d["points"][5]["side"] == "high"
    assert [x["decision"] for x in d["decisions"]] == ["qualifying"] * 4 + ["qualified", "adjust"]
    assert [x["subgroup_id"] for x in d["decisions"]] == [1, 2, 3, 4, 5, 6]


def test_spec_required_and_bad_limits(monkeypatch):
    for ov in ({"LSL": None, "USL": None}, {"LSL": 8.0, "USL": None}, {"LSL": None, "USL": 19.0}):
        r = route(monkeypatch, [13.0], **ov)
        assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED", ov
    r = route(monkeypatch, [13.0], LSL=8.0, USL=None, IS_ONE_SIDED=True, TARGET=None)           # one-sided without a target
    assert r.status_code == 409 and r.json()["code"] == "TARGET_MISSING"
    assert route(monkeypatch, [13.0], LSL=19.0, USL=8.0).status_code == 400
    assert route(monkeypatch, [13.0], LSL=8.0, USL=8.0).status_code == 400


def test_one_sided_route(monkeypatch):
    r = route(monkeypatch, [11.0, 17.0], LSL=None, USL=20.0, IS_ONE_SIDED=True, TARGET=10.0)
    d = r.json()["data"]
    assert r.status_code == 200 and d["one_sided"] is True and d["pc_low"] is None and d["pc_high"] == 15.0
    assert [p["colour"] for p in d["points"]] == ["green", "yellow"]


def test_nothing_is_written_as_a_control_chart_signal(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[13.0] * 5 + [20.0])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0}
    with TestClient(app) as c:
        c.get("/api/v1/parameters/1/pre-control", params=PARAMS)
    assert fake.signal_calls == [] and fake.stored_signals == []
