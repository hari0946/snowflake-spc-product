import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from scipy.stats import chi2

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, dispersion_test, p_chart, pbar_of
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
D, N = [4, 6, 3, 5, 7], [100] * 5


def test_the_row_example():
    r = p_chart(D, N)
    assert_close(r.pbar, 0.0500)
    assert_close(np.sqrt(0.05 * 0.95 / 100), 0.0218)
    assert_close(r.ucl[0], 0.1154)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0] is True                       # 0.05 - 0.0654 = -0.0154 -> 0
    assert_close(r.dispersion.chi2, 2.1053) and r.dispersion.df == 4 and r.dispersion.verdict == "binomial_ok"
    assert_close(r.dispersion.sigma_z, np.sqrt(2.1053 / 4), 1e-4)
    assert r.small_count_warning is False                                        # n p_bar = 5 is not below 5
    assert_close(r.z[0], (0.04 - 0.05) / np.sqrt(0.05 * 0.95 / 100), 1e-9)


def test_boundary_n_400_with_the_same_pbar():
    r = p_chart([5], [400], pbar=0.05)
    assert_close(r.ucl[0], 0.0827)
    assert_close(r.lcl[0], 0.0173)
    assert r.lcl_is_clamped == [False]


def test_the_centre_is_the_pooled_proportion_not_the_mean_of_p():
    assert pbar_of([1, 5], [10, 100]) == pytest.approx(6 / 110) and 6 / 110 != pytest.approx((0.1 + 0.05) / 2)
    r = p_chart([1, 5], [10, 100], baseline=([4, 6, 3, 5, 7], [100] * 5))
    assert r.pbar == pytest.approx(0.05)                                         # centre from the baseline, not from these samples


def test_ucl_clamped_at_one_and_small_counts():
    r = p_chart([2], [3], pbar=0.9)
    assert r.ucl == [1.0] and r.small_count_warning is True                      # n (1 - p_bar) = 0.3 < 5
    assert p_chart([5], [100], pbar=0.05).small_count_warning is False
    assert p_chart([5], [99], pbar=0.05).small_count_warning is True             # n p_bar = 4.95
    assert p_chart([95], [100], pbar=0.95).small_count_warning is False           # n (1 - p_bar) = 5


def test_dispersion_verdicts():
    over = dispersion_test([1, 14, 2, 13, 0, 15], [100] * 6, 0.075)
    assert over.verdict == "overdispersed" and over.chi2 > chi2.ppf(0.975, 5)
    under = dispersion_test([5, 5, 5, 5, 5, 5, 5, 5], [100] * 8, 0.05)
    assert under.verdict == "underdispersed" and under.chi2 == 0.0
    assert dispersion_test([5], [100], 0.05) is None


def test_edges():
    for d, n in (([1], [0]), ([5], [4]), ([-1], [10]), ([1.5], [10]), ([1], [10.5]), ([np.nan], [10])):
        with pytest.raises(InvalidCounts):
            p_chart(d, n, pbar=0.1)
    with pytest.raises(InvalidCounts) as e:
        p_chart([1, 12, 3], [10, 10, 0], pbar=0.1)
    assert e.value.rows == [1, 2]
    for d in ([0, 0, 0], [10, 10]):
        with pytest.raises(ZeroVariance):
            p_chart(d, [10] * len(d))
    with pytest.raises(InsufficientData):
        p_chart([], [])


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="P_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, d, n, limits=None, ch=None):
    fake = FakeRepo(monkeypatch, values=[], chart=ch or chart(), limits=limits or [])
    fake.inspections = inspections_frame(d, n)
    return fake


def get(params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_trial_series_row_example(monkeypatch):
    setup(monkeypatch, D, N)
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["defectives"] for x in p] == D and [x["n"] for x in p] == N and p[0]["inspection_id"] == "5000"
    assert_close(p[0]["value"], 0.04)
    assert_close(p[0]["ucl"], 0.1154)
    assert p[0]["lcl"] == 0.0
    assert d["limits"][0]["pbar"] == pytest.approx(0.05) and d["limits"][0]["is_trial"] is True
    assert d["dispersion"] is None and d["small_count_warning"] is False             # fewer than 20 samples: trial limits, no dispersion verdict
    assert all(x["signals"] == [] for x in p)


def test_freeze_and_signals_use_per_sample_limits(monkeypatch):
    setup(monkeypatch, D + [20, 6], N + [100, 400])
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    f = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(f["cl"], 0.05) and f["sigma_method"] == "binomial" and f["n_points"] == 5
    assert_close(f["ucl"], 0.05 + 3 * np.sqrt(0.05 * 0.95 / 100), 1e-9)
    row = frozen_row("2026-01-01 00:05", None, 1, cl=0.05, sigma=float(np.sqrt(0.05 * 0.95)))
    row.update(UCL=0.1154, LCL=0.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, D + [20, 6, 8], N + [100, 400, 400], limits=[row])
    p = get().json()["data"]["points"]
    assert [x["signals"] for x in p[:5]] == [[]] * 5                              # baseline points: before the frozen row
    assert [s["rule_code"] for s in p[5]["signals"]] == ["beyond_limit"] and p[5]["z"] > 3        # 0.20 > UCL 0.1154
    assert [s["side"] for s in p[6]["signals"]] == ["low"]                         # 6/400 = 0.015 < LCL(400) = 0.0173
    assert p[6]["lcl"] == pytest.approx(0.0173, abs=1e-4)


def test_low_side_signal_only_when_the_lcl_is_above_zero(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=float(np.sqrt(0.05 * 0.95)))
    row.update(UCL=0.1, LCL=0.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, [0, 1], [100, 1000], limits=[row])
    p = get().json()["data"]["points"]
    assert p[0]["signals"] == [] and p[0]["lcl"] == 0.0                           # 0 defectives of 100: LCL clamped, no low signal
    assert [s["side"] for s in p[1]["signals"] if s["rule_code"] == "beyond_limit"] == ["low"]                        # 1 of 1000: p = 0.001 < LCL 0.0270


def test_invalid_rows_are_400(monkeypatch):
    setup(monkeypatch, [3, 12, 2], [100, 10, 0])
    r = get()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION" and r.json()["inspection_ids"] == [5001, 5002]
    setup(monkeypatch, [3, 12, 2], [100, 10, 0])
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400


def test_pbar_zero_has_no_limits(monkeypatch):
    setup(monkeypatch, [0, 0, 0, 0, 0], N)
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [0, 0, 0, 0, 0], N)
    d = get().json()["data"]
    assert d["limits"] == [] and all(x["ucl"] is None for x in d["points"])


def test_signals_route_is_not_available(monkeypatch):
    setup(monkeypatch, D, N)
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/signals", params=Q).status_code == 400
