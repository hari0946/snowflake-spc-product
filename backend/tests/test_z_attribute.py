import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, standardized_p_or_u_chart_z_chart as zc
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def test_row_examples():
    r = zc("P", [12, 11], [100, 100], center=0.05)
    assert_close(r.z[0], 3.2118) and r.z[0] > 3                              # signal
    assert_close(r.z[1], 2.7530) and r.z[1] < 3
    assert_close(0.07 / 0.021794, 3.2118)
    u2 = zc("U", [6], [2], center=34 / 12)                                   # ... and u = 3 over n = 2
    assert_close(u2.z[0], 0.1400)
    assert u2.value == [3.0] and u2.expected_count == pytest.approx([2 * 34 / 12])
    assert (u2.ucl, u2.lcl) == (3.0, -3.0)


def test_caution_for_small_expected_counts():
    r = zc("P", [0, 1, 6], [50, 80, 100], center=0.05)
    assert r.expected_count == pytest.approx([2.5, 4.0, 5.0]) and r.caution == [True, True, False]    # exactly 5 is not caution
    assert zc("U", [1], [1], center=2.0).caution == [True]


def test_centre_from_baseline_and_edges():
    r = zc("P", [12], [100], baseline=([4, 6, 3, 5, 7], [100] * 5))
    assert r.center_raw == pytest.approx(0.05) and r.z[0] > 3
    for fam, c, n in (("P", [0, 0], [100, 100]), ("P", [10], [10]), ("U", [0, 0], [2, 3])):
        with pytest.raises(ZeroVariance):
            zc(fam, c, n)
    with pytest.raises(InvalidCounts):
        zc("P", [5], [4], center=0.1)
    with pytest.raises(ValueError):
        zc("X", [1], [1])


def chart(fam="P", **kw):
    base = dict(CHART_TYPE=f"Z_{fam}", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, x, n, fam="P", limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(fam), limits=limits or [])
    fake.inspections = inspections_frame(x if fam == "P" else [0] * len(x), n, defects=None if fam == "P" else x)


def get():
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_p(monkeypatch):
    row = frozen_row("2026-01-01 00:05", None, 1, cl=0.05, sigma=float(np.sqrt(0.05 * 0.95)))
    row.update(UCL=0.1154, LCL=0.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, [4, 6, 3, 5, 7, 12, 11, 0], [100] * 7 + [40], limits=[row])
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    lim = d["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["center_raw"] == pytest.approx(0.05)
    p = d["points"]
    assert p[5]["count"] == 12 and p[5]["n"] == 100 and p[5]["raw_value"] == pytest.approx(0.12) and p[5]["z"] == pytest.approx(3.2118, abs=1e-4)
    assert p[5]["expected_count"] == pytest.approx(5.0) and p[5]["caution"] is False
    assert [any(s["rule_code"] == "beyond_limit" for s in x["signals"]) for x in p[5:]] == [True, False, False] and p[6]["z"] == pytest.approx(2.7530, abs=1e-4)
    assert p[7]["caution"] is True and "CAUTION_SMALL_EXPECTED_COUNT" in d["warnings"] and p[7]["expected_count"] == pytest.approx(2.0)


def test_a_caution_point_beyond_3_still_signals_but_is_excluded_from_zone_rules(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=float(np.sqrt(0.05 * 0.95)))
    row.update(UCL=0.1, LCL=0.0, N_POINTS=5, SIGMA_METHOD="binomial")
    setup(monkeypatch, [4, 12], [50, 50], limits=[row])                       # n p_bar = 2.5 < 5: caution; 12/50 -> z far above 3
    p = get().json()["data"]["points"]
    assert p[1]["caution"] is True and [s["rule_code"] for s in p[1]["signals"]] == ["beyond_limit"]


def test_trial_u_and_errors(monkeypatch):
    setup(monkeypatch, [6, 9, 4, 10, 5, 3], [2, 3, 2, 3, 2, 2], fam="U")
    d = get().json()["data"]
    assert d["limits"][0]["is_trial"] is True and d["limits"][0]["center_raw"] == pytest.approx(34 / 12)
    assert d["points"][0]["units"] == 2 and d["points"][0]["raw_value"] == 3.0 and d["points"][0]["z"] == pytest.approx(0.1400, abs=1e-4)
    assert all(p["signals"] == [] for p in d["points"])
    setup(monkeypatch, [0] * 5, [100] * 5)
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [3, 12], [100, 10])
    assert get().status_code == 400
    setup(monkeypatch, [4, 6, 3, 5, 7], [100] * 5)
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["data"]
    assert f["cl"] == pytest.approx(0.05) and f["sigma_method"] == "binomial" and f["n_points"] == 5
