"""Quality gates for item [169] MTBF and availability."""
import json
import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import supporting as sp
from tests.fakes import FakeRepo

Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-05T00:00:00Z"}


def _get(monkeypatch, events, micro=None):
    f = FakeRepo(monkeypatch, values=[])
    if micro is not None:
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MICRO_STOP_MINUTES": micro}))
    f.events = events
    with TestClient(app) as c:
        return c.get("/api/v1/assets/M1/reliability", params=Q).json()["data"]


def test_169_1():
    m = sp.mtbf_and_availability(1000, 4, 40)
    assert m["mtbf_h"] == 250.0 and m["mttr_h"] == 10.0 and abs(m["availability"] - 250 / 260) <= 1e-4 and abs(250 / 260 - 0.9615) <= 1e-4
    z = sp.mtbf_and_availability(1000, 0, 0)
    assert abs(z["mtbf_lower_95_h"] - 1000 / 2.9957) <= 1e-1 and abs(1000 / -math.log(0.05) - 333.8) <= 1e-1


def test_169_2():
    assert sp.merge_intervals([(0, 5), (3, 8)]) == [(0, 8)]                       # two overlapping 5 h events = 8 h union
    a, b = (0.0, 5 * 3600.0), (0.0, 5 * 3600.0)
    assert sum(y - x for x, y in sp.merge_intervals([a, b])) == 5 * 3600.0         # two identical 5 h events = 5 h


def test_169_3(monkeypatch):
    d = _get(monkeypatch, [[1, "M1", "BREAKDOWN", "2026-01-04 20:00:00", None, None]])
    assert d["open_event"] is True and d["failures"] == 1
    assert d["unplanned_down_h"] == pytest.approx(4.0)                              # clipped at the window end (2026-01-05 00:00)


def test_169_4(monkeypatch):
    d = _get(monkeypatch, [[1, "M1", "BREAKDOWN", "2026-01-01 10:00:00", "2026-01-01 12:00:00", None]])
    assert d["availability"] == pytest.approx(d["operating_h"] / (d["operating_h"] + d["unplanned_down_h"] ))
    assert d["operating_h"] + d["unplanned_down_h"] + d["planned_down_h"] == pytest.approx(d["scheduled_h"])


def test_169_5(monkeypatch):
    ev = [[1, "M1", "BREAKDOWN", "2026-01-01 10:00:00", "2026-01-01 10:02:00", None], [2, "M1", "BREAKDOWN", "2026-01-02 10:00:00", "2026-01-02 12:00:00", None]]
    d = _get(monkeypatch, ev, micro=5)
    assert d["micro_stops"] == 1 and d["failures"] == 1                              # the 2-minute stop is counted separately and kept out of MTBF
    assert d["mtbf_h"] == pytest.approx(d["operating_h"] / 1)
