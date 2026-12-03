"""Guardrails item 63: Combined Shewhart and CUSUM. One test per guardrail: test_g63_<n>."""
import numpy as np
import pandas as pd
import pytest

from app.errors import ZeroVariance
from app.spc.charts_time_weighted import COMBINED_CUSUM_CODES, combined_shewhart_and_cusum as combined, shewhart_code
from tests.test_cusum import with_shewhart

T = pd.date_range("2026-01-01", periods=12, freq="min")


def test_g63_1(monkeypatch):
    r = combined([13.0, 14.0, 13.1], T[:3], 13.0, 1.0, 0.5, 5.0, 2.5)                  # still computed
    assert len(r.shewhart) == 3
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, '{"L": 2.5}']]).json()["data"]
    assert "SHEWHART_L_BELOW_3" in d["warnings"] and d["design"]["shewhart_L"] == 2.5
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, '{"L": 3.5}']]).json()["data"]
    assert "SHEWHART_L_BELOW_3" not in d["warnings"]


def test_g63_2(monkeypatch):
    with pytest.raises(ZeroVariance):
        combined([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0, 3.5)
    for k, h, L in ((0.0, 5.0, 3.5), (0.5, 0.0, 3.5), (0.5, 5.0, 0.0), (0.5, 5.0, -3.0), (0.5, 5.0, float("nan")), (float("inf"), 5.0, 3.5), (0.5, 5.0, float("inf"))):
        with pytest.raises(ValueError) as e:
            combined([13.0], T[:1], 13.0, 1.0, k, h, L)
        assert getattr(e.value, "status_code", None) == 400
    for bad in ('{"L": 0}', '{"L": -1}', '{"L": "x"}'):
        r = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, bad]])
        assert r.status_code == 400


def test_g63_3():
    on = combined([13.0 + 3.5, 13.0 - 3.5, 13.0 + 3.5001], T[:3], 13.0, 1.0, 0.5, 50.0, 3.5)
    assert on.shewhart == [None, None, "high"]                                          # exactly L_s sigma is not a Shewhart signal (strict)
    r = combined([13.0 + 0.5 + 5.0, 13.0], T[:2], 13.0, 1.0, 0.5, 5.0, 100.0)
    assert r.cusum.c_plus[0] == pytest.approx(5.0) and r.cusum.signal[0] is None        # C+ exactly H: no CUSUM signal either (strict)


def test_g63_4(monkeypatch):
    allowed = {*COMBINED_CUSUM_CODES, shewhart_code(3.5)}
    assert allowed == {"CUSUM_HIGH", "CUSUM_LOW", "SHEWHART_3_5"}
    d = with_shewhart(monkeypatch, [20.0, 24.0, 6.0, 1.0], [["SHEWHART_CUSUM", True, None]]).json()["data"]
    seen = {s["rule_code"] for p in d["points"] for s in p["signals"]}
    assert seen and seen <= allowed and {"CUSUM_HIGH", "SHEWHART_3_5"} <= seen
    assert {s["rule_code"] for p in d["points"] for s in p["signals"] if s["side"] == "low"} <= {"CUSUM_LOW", "SHEWHART_3_5"}
    from app.models.charts import SeriesOut
    SeriesOut.model_validate(d)                                                         # the response model accepts them
