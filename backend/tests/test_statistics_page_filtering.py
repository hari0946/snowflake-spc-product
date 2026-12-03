"""Every route the Statistics page calls must really limit its answer to the selected machine, product and time range, not merely accept the parameters.

Method: ask each route for product A on machine M1 inside a window, once on data that also holds unwanted rows, and once on data that holds ONLY the selected
rows. The two answers must be identical. Each kind of unwanted row is tried on its own (another product, another machine, before the start, from the end on),
then all together. In-memory data only: this does NOT verify Snowflake SQL. The specification limits below exist only
in this test, so that the capability routes can calculate."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from tests import ui_fake_server as server

PID = 77
START, END = "2026-01-01T01:00:00Z", "2026-01-01T03:00:00Z"        # holds minutes 60 to 179; the end itself is outside
Q = {"from": START, "to": END, "machine_id": "M1", "product_id": "A"}


def _rows(values, product, first_minute, first_id, machine="M1"):
    df = server.measurements_frame(values, start=str(pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=first_minute)), first_id=first_id)
    df["PARAM_ID"], df["PRODUCT_ID"], df["MACHINE_ID"] = PID, product, machine
    return df


rng = np.random.default_rng(11)
SELECTED = _rows(list(rng.normal(10, 0.5, 120)), "A", 60, 1000)
UNWANTED = {
    "other_product": _rows(list(rng.normal(30, 5, 120)), "B", 60, 5000),                       # same machine and times
    "other_machine": _rows(list(rng.normal(55, 7, 120)), "A", 60, 7000, machine="M2"),         # same product and times
    "before_start": _rows(list(rng.normal(-15, 3, 60)), "A", 0, 3000),                         # same stream; the last one is one minute before the start
    "from_end_on": _rows(list(rng.normal(-40, 9, 60)), "A", 180, 9000),                        # same stream; the first one is exactly at the end
}
UNWANTED["all_together"] = pd.concat(list(UNWANTED.values()), ignore_index=True)


def _get(path, **extra):
    return lambda c: c.get(f"/api/v1/parameters/{PID}/{path}", params={**Q, **extra})


def _post(path):
    return lambda c: c.post(f"/api/v1/parameters/{PID}/{path}", params=Q)


STATS = ["mean", "median", "mode", "variance", "stddev", "population-variance", "sem", "cv", "skewness", "kurtosis", "quartiles", "mad"]
ROUTES = {
    **{s: _get(f"stats/{s}") for s in STATS},
    "range": _get("stats/range", by="all"), "percentile": _get("stats/percentile", p=90),
    **{s: _get(f"stats/{s}", confidence=0.95) for s in ("mean-ci", "sigma-ci", "prediction-interval")},
    "tolerance-interval": _get("stats/tolerance-interval", coverage=0.99, confidence=0.95),
    "zscores": _get("zscores", mode="descriptive"), "moving-range": _get("moving-range"),
    "sigma/pooled": _get("sigma/pooled", subgroup_size=5), "grand-mean": _get("stats/grand-mean", subgroup_size=5),
    "subgroups": _get("subgroups", n=5), "subgroup-stats": _get("subgroup-stats", subgroup_size=5), "sigma": _get("sigma", method="all", subgroup_size=5),
    "capability": _get("capability", subgroup_size=5, confidence=0.95), "capability/non-normal": _get("capability/non-normal"),
    "box-cox": _post("transform/box-cox/fit"), "johnson": _post("transform/johnson/fit"), "distribution-fit": _post("distribution-fit"),
    **{s: _get(s) for s in ("normality", "outliers/modified-z", "outliers/grubbs", "autocorrelation", "independence-test", "runs-test", "trend-test")},
}


def _answer(monkeypatch, frame, call):
    server.install(monkeypatch)

    async def parameter(param_id):
        return repo.DictResult({"PARAM_ID": PID, "MACHINE_ID": "M1", "TAG": "T", "UOM": None, "LSL": 8.0, "USL": 12.0, "TARGET": 10.0, "RESOLUTION": None, "IS_ONE_SIDED": False,
                                "IS_CONTROL_MATERIAL": False, "EXPECTED_DRIFT": False, "IS_CUSTOMER_CRITICAL": False}, "q")
    monkeypatch.setattr(repo, "fetch_parameter", parameter)
    monkeypatch.setattr(server, "_frames", lambda param_id: frame)
    with TestClient(app) as c:
        r = call(c)
    assert r.status_code == 200, r.text
    return r.json()["data"]


def _mixed(kind):
    return pd.concat([SELECTED, UNWANTED[kind]], ignore_index=True)


@pytest.mark.parametrize("name", sorted(ROUTES))
def test_answer_depends_only_on_the_selected_rows(name, monkeypatch):
    alone = _answer(monkeypatch, SELECTED, ROUTES[name])
    for kind in UNWANTED:
        assert _answer(monkeypatch, _mixed(kind), ROUTES[name]) == alone, f"{name} changed because of rows: {kind}"


def test_dixon_depends_only_on_the_selected_rows(monkeypatch):
    """Dixon's test takes 3 to 30 readings, so it gets its own, shorter selection."""
    few = SELECTED.iloc[:20]
    call = _get("outliers/dixon")
    alone = _answer(monkeypatch, few, call)
    for kind in UNWANTED:
        assert _answer(monkeypatch, pd.concat([few, UNWANTED[kind]], ignore_index=True), call) == alone, f"changed because of rows: {kind}"


# How to change a request so that it reaches one kind of unwanted row (the route requires a machine and a product, so those are switched, not left out).
LOOSER = {"other_product": {"product_id": "B"}, "other_machine": {"machine_id": "M2"},
          "before_start": {"from": "2026-01-01T00:00:00Z"}, "from_end_on": {"to": "2026-01-01T05:00:00Z"}}


@pytest.mark.parametrize("kind", sorted(LOOSER))
def test_each_kind_of_unwanted_row_would_change_the_answer_if_its_filter_were_not_applied(kind, monkeypatch):
    """Control: without this, equal answers above could mean the unwanted rows never mattered."""
    query = {**Q, **LOOSER[kind]}
    loose = lambda c: c.get(f"/api/v1/parameters/{PID}/stats/mean", params=query)
    assert _answer(monkeypatch, _mixed(kind), loose)["mean"] != _answer(monkeypatch, SELECTED, ROUTES["mean"])["mean"]


def test_the_method_does_detect_a_route_that_cannot_filter(monkeypatch):
    """Control: the older Grubbs POST route takes no product, so product B rows change its answer. The page calls the filtered GET route instead."""
    grubbs = lambda c: c.post("/api/v1/analysis/outliers/grubbs", json={"param_id": PID, "window": {"from": START, "to": END}})
    assert _answer(monkeypatch, SELECTED, grubbs) != _answer(monkeypatch, _mixed("other_product"), grubbs)


@pytest.mark.parametrize("group", ["quick", "slow"])
def test_the_combined_answer_depends_only_on_the_selected_rows(group, monkeypatch):
    call = _get("page-statistics", subgroup_size=5, group=group)

    def results(frame):
        data = _answer(monkeypatch, frame, call)["results"]
        return {k: (r["status"], r["body"].get("data", r["body"])) for k, r in data.items()}

    alone = results(SELECTED)
    for kind in UNWANTED:
        mixed = results(_mixed(kind))
        assert [k for k in alone if mixed[k] != alone[k]] == [], f"changed because of rows: {kind}"
