"""Quality gates for item [198] Logic: Control limits are not specification limits."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import charts as charts_service
from app.spc.logic import check_manual_limits, control_limits_are_not_specification_limits as nsl, natural_process_limits
from tests.fakes import FakeRepo
from tests.test_logic_routes import QE, client
from tests.fixtures import SAMPLE_A


def test_198_1():
    x = nsl("XBAR_R", 8.0, 19.0, 13.0)
    assert x["spec_lines"] is None and x["allows_spec_lines"] is False
    i = nsl("I_MR", 8.0, 19.0, 13.0)
    assert i["spec_lines"] == {"lsl": 8.0, "usl": 19.0, "target": 13.0} and i["allows_spec_lines"] is True


def test_198_2(monkeypatch):
    with pytest.raises(ValueError):
        check_manual_limits(8.0, 19.0, 8.0, 19.0)
    fake, c = client(monkeypatch, SAMPLE_A, limits=[])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0}
    with c:
        r = c.post("/api/v1/charts/10/limits/manual", json={"mu0": 13.5, "sigma0": 11 / 6, "justification": "equal to the spec"}, headers=QE)
    assert r.status_code == 400 and r.json()["code"] == "LIMITS_EQUAL_SPEC" and fake.inserted_limits == []


def test_198_3():
    lo, hi = natural_process_limits(13.5, 1.7197)
    assert abs(lo - 8.3409) <= 1e-4 and abs(hi - 18.6591) <= 1e-4 and (lo, hi) != (8.0, 19.0)


def test_198_4():
    assert set(charts_service.LIMIT_SOURCES) == {"phase1", "standard_given", "acceptance"} and charts_service.LIMIT_SOURCE_BASELINE == "phase1"
    import asyncio
    with pytest.raises(ValueError):
        asyncio.run(charts_service.store_limits(1, None, "alice", limit_source="BASELINE"))


def test_198_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[10, 12, 14, 16, 18, 11, 13, 15, 17, 19])
    f.parameter_overrides = {"LSL": 8.0, "USL": 20.0, "TARGET": 14.0}
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/pre-control", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"})
    assert r.status_code == 200 and r.json()["data"]["label"] == "not a control chart"
