import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SpreadSeriesOut
from app.spc import constants
from app.spc.charts_variables import i_chart_individuals, moving_range_mr_chart as mr_chart
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

SPREAD = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "panel": "spread"}
H = {"X-User": "alice", "X-Role": "quality_engineer"}


def test_sample_a():
    r = mr_chart(SAMPLE_A)
    assert_close(r.cl, 2.5556)
    assert_close(constants.D4(2), 3.266532, 1e-6)
    assert_close(r.ucl, 8.3478)
    assert abs(r.ucl - 3.267 * r.cl) > 5e-4                          # the rounded 3.267 would give 8.3490
    assert r.lcl == 0.0 and r.lcl_is_clamped is True and max(r.mr) == 4.0 and len(r.mr) == 9
    assert_close(r.sigma, r.cl / 1.1283791670955126, 1e-9)


def test_given_mrbar_and_edges():
    assert_close(mr_chart([0.0, 5.0], 2.0).ucl, 3.266532 * 2.0, 1e-5)
    with pytest.raises(InsufficientData):
        mr_chart([1.0])
    with pytest.raises(ZeroVariance):
        mr_chart([3.0, 3.0, 3.0])
    with pytest.raises(ValueError):
        mr_chart([1.0, 2.0], -1.0)


def mr_response(monkeypatch, values, row_method="mr", chart=None, rows=True, exclusions=None):
    lim = i_chart_individuals(SAMPLE_A, "mr" if row_method == "mr" else "median_mr")
    row = frozen_row("2026-01-01 00:10", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=10, SIGMA_METHOD=row_method)
    fake = FakeRepo(monkeypatch, values=values, chart=chart or chart_row(), limits=[row] if rows else [])
    if exclusions:
        fake.exclusion_reasons = exclusions
        fake.excluded_ids = list(exclusions)
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=SPREAD)


def test_panel_in_control_and_limits(monkeypatch):
    r = mr_response(monkeypatch, SAMPLE_A)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SpreadSeriesOut.model_json_schema()).validate(d)
    assert d["panel"] == "spread" and d["chart_type"] == "I_MR" and d["in_control"] is True
    assert len(d["points"]) == 9 and max(p["value"] for p in d["points"]) == 4.0       # i >= 2: nine moving ranges
    assert d["points"][0]["measurement_id"] == d["points"][0]["point_id"] == "1001" and d["points"][0]["subgroup_id"] is None
    lim = d["limits"][0]
    assert_close(lim["cl"], 2.5556)
    assert_close(lim["ucl"], 8.3478)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True and lim["limit_id"] == 1
    assert all(p["signals"] == [] for p in d["points"])


def test_boundary_mr_8_35_is_flagged(monkeypatch):
    d = mr_response(monkeypatch, list(SAMPLE_A) + [13.0 + 8.35]).json()["data"]          # last reading 13 -> 21.35
    p = d["points"][-1]
    assert_close(p["value"], 8.35, 1e-9) and [(s["rule_code"], s["side"]) for s in p["signals"]] == [("beyond_limit", "high")]
    assert d["in_control"] is False
    d = mr_response(monkeypatch, list(SAMPLE_A) + [13.0 + 8.34]).json()["data"]
    assert d["points"][-1]["signals"] == [] and d["in_control"] is True


def test_no_low_signal_when_the_range_is_zero(monkeypatch):
    d = mr_response(monkeypatch, list(SAMPLE_A) + [13.0]).json()["data"]               # MR = 0, on the clamped floor
    assert d["points"][-1]["value"] == 0.0 and d["points"][-1]["signals"] == []


def test_median_mr_row_takes_mrbar_from_the_baseline(monkeypatch):
    d = mr_response(monkeypatch, SAMPLE_A, row_method="median_mr").json()["data"]
    assert_close(d["limits"][0]["cl"], 2.5556)                         # not median(MR) / 0.954 * d2


def test_trial_without_frozen_row(monkeypatch):
    d = mr_response(monkeypatch, list(SAMPLE_A) + [40.0], rows=False).json()["data"]
    assert d["limits"][0]["is_trial"] is True and d["limits"][0]["limit_id"] is None
    assert all(p["signals"] == [] for p in d["points"])


def test_excluded_reading_is_bridged(monkeypatch):
    d = mr_response(monkeypatch, [10.0, 12.0, 30.0, 11.0], rows=False, exclusions={1002: "bad batch 17"}).json()["data"]
    assert [p["value"] for p in d["points"]] == [2.0, 1.0]            # |11 - 12| across the excluded 30


def test_other_chart_types_and_edges(monkeypatch):
    r = mr_response(monkeypatch, SAMPLE_A, chart=chart_row(CHART_TYPE="XBAR_BETWEEN"))
    assert r.status_code == 400
    d = mr_response(monkeypatch, [5.0], rows=False).json()["data"]
    assert d["points"] == [] and d["limits"] == []
    d = mr_response(monkeypatch, [5.0] * 6, rows=False).json()["data"]                  # MR_bar = 0: no limits
    assert d["limits"] == []


def test_i_overall_chart_uses_its_baseline_mr(monkeypatch):
    lim_row = frozen_row("2026-01-01 00:10", None, 1, cl=13.5, sigma=1.5811)
    lim_row.update(UCL=18.2434, LCL=8.7566, N_POINTS=10, SIGMA_METHOD="overall")
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(CHART_TYPE="I_OVERALL"), limits=[lim_row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=SPREAD).json()["data"]
    assert d["chart_type"] == "I_OVERALL"
    assert_close(d["limits"][0]["cl"], 2.5556)
