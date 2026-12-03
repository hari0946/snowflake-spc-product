"""Guardrails item 13: Quartiles and IQR. One test per guardrail: test_g13_<n>."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats, distribution_checks as dc
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/quartiles"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
ZERO_IQR = [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 1.0, 9.0]


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g13_1(monkeypatch):
    for vals in ([], [1.0], [1.0, 2.0, 3.0]):
        r = _get(monkeypatch, vals)
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4, vals
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).status_code == 200


def test_g13_2(monkeypatch):
    d = _get(monkeypatch, ZERO_IQR).json()["data"]
    assert d["iqr"] == 0.0 and d["iqr_zero"] is True
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).json()["data"]["iqr_zero"] is False
    # the box-plot fence and the bin-width function fall back instead of dividing by the IQR
    fences = dc.box_plot_fences(ZERO_IQR)
    assert fences["spread_too_small"] is True and fences["lower_fence"] is None and fences["outliers"] == []
    h = dc.histogram_bins(ZERO_IQR, bins="auto")
    assert h is not None and np.isfinite(sum(h["counts"])) if "counts" in h else h is not None


def test_g13_3(monkeypatch):
    d = _get(monkeypatch, ZERO_IQR).json()["data"]
    assert d["robust_sigma_iqr"] is None and d["robust_sigma_reason_code"] == "IQR_ZERO"
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).json()["data"]
    assert d["robust_sigma_reason_code"] is None and abs(d["robust_sigma_iqr"] - d["iqr"] / 1.349) < 1e-12
    assert basic_stats.quartiles_and_iqr([5, 5, 5, 5]).robust_sigma_iqr is None


def test_g13_4(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 4.0, 5.0])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 5 and d["median"] == 3.0 and m["n_null"] == 2
