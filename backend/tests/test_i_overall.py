import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_variables import i_chart_individuals, i_chart_with_overall_limits as io, runs_test_median
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}


def test_sample_a():
    r = io(SAMPLE_A)
    assert_close(r.cl, 13.5)
    assert_close(r.sigma, 1.5811)
    assert_close(r.ucl, 18.2434)
    assert_close(r.lcl, 8.7566)
    assert r.is_trial is True and r.n == 10
    assert_close(r.sigma, float(np.std(SAMPLE_A, ddof=1)), 1e-12)             # divisor n - 1, no c4


def test_narrower_than_the_moving_range_limits_here():
    r, mr = io(SAMPLE_A), i_chart_individuals(SAMPLE_A)
    assert_close(r.ucl - r.lcl, 9.4868, 1e-3)                    # 2 * 4.7434
    assert_close(mr.ucl - mr.cl, 6.7944, 1e-3)
    assert r.ucl - r.cl < mr.ucl - mr.cl
    assert_close(r.sigma_mr, 2.2648, 1e-4)
    assert_close(r.ratio_overall_to_mr, 1.5811 / 2.2648, 1e-4)
    assert r.suggest_i_mr is True                                            # 0.70 < 1.2


def test_ratio_above_1_2_does_not_suggest_i_mr():
    drift = list(range(30))                                                  # s large, moving ranges all 1
    r = io(drift)
    assert r.ratio_overall_to_mr > 1.2 and r.suggest_i_mr is False and r.is_trial is False


def test_edges():
    with pytest.raises(InsufficientData):
        io([5.0])
    with pytest.raises(ZeroVariance):
        io([5.0, 5.0, 5.0])
    assert io([1.0, 2.0, 4.0] * 10).is_trial is False and io([1.0, 2.0, 4.0] * 9 + [1.0]).is_trial is True


def test_runs_test():
    z, failed = runs_test_median(SAMPLE_A)                                   # alternating: too many runs
    assert_close(z, 3 / math.sqrt(2000 / 900), 1e-9) and failed is True
    step = [1.0] * 10 + [9.0] * 10                                           # one step change: 2 runs
    z, failed = runs_test_median(step)
    assert failed is True and z < -1.96
    rng = np.random.default_rng(5)
    assert runs_test_median(rng.normal(0, 1, 100))[1] is False
    assert runs_test_median([1.0, 2.0, 3.0]) is None                         # fewer than 10 readings
    assert runs_test_median([5.0] * 12) is None                              # all on the median


# ---- routes ----

def ch(**kw):
    return chart_row(**{"CHART_TYPE": "I_OVERALL", **kw})


def series(monkeypatch, values, chart=None):
    lim = io(SAMPLE_A)
    row = frozen_row("2026-01-01 00:10", None, 1, cl=lim.cl, sigma=lim.sigma)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=10, SIGMA_METHOD="overall")
    FakeRepo(monkeypatch, values=values, chart=chart or ch(), limits=[row])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_freeze_stores_overall_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=ch())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201 and d["sigma_method"] == "overall" and d["n_points"] == 10
    assert_close(d["ucl"], 18.2434)
    assert_close(d["lcl"], 8.7566)
    assert_close(d["sigma"], 1.5811)


def test_series_boundary_and_notices(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_A) + [18.24, 18.25]).json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    assert d["points"][10]["signals"] == [] and d["points"][10]["value"] == 18.24
    assert [(s["rule_code"], s["side"]) for s in d["points"][11]["signals"]] == [("beyond_limit", "high")]
    assert d["limits"][0]["sigma_method"] == "overall" and d["limits"][0]["is_trial"] is True
    assert_close(d["sigma_mr"], 2.2648, 1e-4)
    assert_close(d["ratio_overall_to_mr"], 0.6981, 1e-3)
    assert d["warnings"] == ["USE_I_MR", "BASELINE_RUNS_TEST_FAILED"]
    assert d["autocorrelation"] is not None and "normality_warning" in d


def test_only_beyond_limit_is_active_whatever_the_rule_set(monkeypatch):
    from app.spc import rules

    def spy(ctx, params=None):
        return [rules.make_signal(i, "SPY", "UPPER", "low", [i]) for i in range(len(ctx.x))]

    monkeypatch.setattr(rules, "RULES", {**rules.RULES, "SPY": spy})
    monkeypatch.setattr(rules, "RULE_SETS", {**rules.RULE_SETS, "WE": ("beyond_limit", "SPY")})
    d = series(monkeypatch, list(SAMPLE_A) + [18.25], chart=ch(RULE_SET="WE")).json()["data"]
    assert {s["rule_code"] for p in d["points"] for s in p["signals"]} == {"beyond_limit"}
    d = series(monkeypatch, list(SAMPLE_A) + [18.25], chart=chart_row()).json()["data"]          # I_MR keeps its rule set
    assert "SPY" in {s["rule_code"] for p in d["points"] for s in p["signals"]}


def test_zero_variance_422_single_reading_and_i_mr_fields_stay_null(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0] * 6, chart=ch())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    FakeRepo(monkeypatch, values=[5.0], chart=ch())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["sigma_mr"] is None and d["ratio_overall_to_mr"] is None and "USE_I_MR" not in d["warnings"]
