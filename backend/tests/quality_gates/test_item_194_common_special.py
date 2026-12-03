"""Quality gates for item [194] Logic: Common cause and special cause."""
import pandas as pd

from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import OP, client


def _status(c):
    return c.get("/api/v1/charts/10/status").json()["data"]


def test_194_1(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 19, 13])
    with c:
        d = _status(c)
    assert d["status"] == "in_control" and fake.stored_signals == []
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        d = _status(c)
    assert d["status"] == "signal" and len(fake.stored_signals) == 1


def test_194_2(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 22] + [13, 14] * 12)            # the signal is the 25th point from the end
    with c:
        assert _status(c)["status"] == "signal"
    fake, c = client(monkeypatch, [*SAMPLE_A, 22] + [13, 14] * 12 + [13])            # 26th back: outside the window
    with c:
        assert _status(c)["status"] == "in_control"


def test_194_3(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        assert _status(c)["status"] == "signal"
        fake.excluded_ids = [1011]                                         # the signalling reading is excluded
        d = _status(c)
    assert d["status"] == "in_control" and d["open_signals"] == 0


def test_194_4(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        _status(c)
        n = len(fake.stored_signals)
        sid = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]["signal_id"]
        assert c.post(f"/api/v1/signals/{sid}/acknowledge", json={"cause_code": "TOOL", "action_text": "x"}, headers=OP).status_code == 200
        _status(c)
    assert len(fake.stored_signals) == n == 1


def test_194_5(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A] + [13, 14] * 30 + [22])        # a late reading arrives at the end of a long series
    with c:
        _status(c)
    chart_id, rows, window = fake.signal_calls[-1]
    assert window is not None and len(rows) == 1 and rows[0]["point_id"] == 1070
    _, first, last = window
    n_in_window = sum(1 for i in range(71) if first <= pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i) <= last)
    assert n_in_window <= 25                                                 # only the affected window (the last 25 points) is evaluated, not all 71
