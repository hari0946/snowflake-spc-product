import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import InvalidCounts, u_chart
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
C, N = [6, 9, 4, 10, 5], [2, 3, 2, 3, 2]


def test_the_row_example():
    r = u_chart(C, N)
    assert_close(r.ubar, 2.8333)
    assert_close(r.u[0], 3.0000)
    assert_close(2.8333 + 3 * np.sqrt(1.4167), 6.4040)
    assert_close(r.ucl[0], 6.4040)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0] is True                    # -0.7374 -> 0
    assert_close(r.u[1], 3.0000)
    assert_close(r.ucl[1], 5.7488)
    assert r.lcl[1] == 0.0                                                    # -0.0821 -> 0
    assert_close(r.z[0], (3.0 - 34 / 12) / np.sqrt(34 / 12 / 2), 1e-9)


def test_boundary_n_4_lcl_positive():
    r = u_chart([1], [4], ubar=34 / 12)
    assert_close(r.lcl[0], 0.3085) and r.lcl_is_clamped == [False]


def test_fractional_units_and_dispersion():
    r = u_chart([3, 4, 2], [1.5, 2.25, 0.75])
    assert r.ubar == pytest.approx(9 / 4.5)
    over = u_chart([1, 20, 2, 18, 0, 25], [5] * 6)
    assert over.dispersion.verdict == "overdispersed" and over.dispersion.df == 5
    assert u_chart([4, 4, 4, 4, 4, 4], [2] * 6).dispersion.verdict == "underdispersed"
    assert u_chart(C, N).dispersion.verdict == "poisson_ok" and u_chart([3], [1]).dispersion is None


def test_edges():
    for c, n in (([1], [0]), ([1], [-2]), ([-1], [1]), ([1.5], [1]), ([1], [np.nan])):
        with pytest.raises(InvalidCounts):
            u_chart(c, n, ubar=1.0)
    with pytest.raises(ZeroVariance):
        u_chart([0, 0], [2, 3])
    r = u_chart([20], [2], baseline=(C, N))
    assert r.ubar == pytest.approx(34 / 12) and r.z[0] > 3


def chart(**kw):
    base = dict(CHART_TYPE="U_CHART", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, c, n, limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(), limits=limits or [])
    fake.inspections = inspections_frame([0] * len(c), n, defects=c)


def get():
    with TestClient(app) as cl:
        return cl.get("/api/v1/charts/10/series", params=Q)


def test_trial_series(monkeypatch):
    setup(monkeypatch, C + [30], N + [2])
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["units"] for x in p] == [2, 3, 2, 3, 2, 2] and [x["defects"] for x in p] == C + [30]
    assert_close(p[0]["value"], 3.0)
    assert_close(p[0]["ucl"], 6.4040)
    assert_close(p[1]["ucl"], 5.7488)
    assert d["limits"][0]["ubar"] == pytest.approx(34 / 12) and d["limits"][0]["is_trial"] is True
    assert d["dispersion"]["verdict"] == "poisson_ok" and all(x["signals"] == [] for x in p)


def test_frozen_signal_and_freeze(monkeypatch):
    setup(monkeypatch, C + [30, 4], N + [2, 3])
    with TestClient(app) as cl:
        f = cl.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and fd["sigma_method"] == "poisson" and fd["n_points"] == 5
    assert_close(fd["cl"], 34 / 12, 1e-9)
    row = frozen_row("2026-01-01 00:05", None, 1, cl=34 / 12, sigma=float(np.sqrt(34 / 12)))
    row.update(UCL=6.0, LCL=0.0, N_POINTS=5, SIGMA_METHOD="poisson")
    setup(monkeypatch, C + [30, 4], N + [2, 3], limits=[row])
    p = get().json()["data"]["points"]
    assert [bool(x["signals"]) for x in p] == [False] * 5 + [True, False]
    assert p[5]["z"] > 3 and p[5]["value"] == 15.0


def test_errors_and_overdispersion_warning(monkeypatch):
    setup(monkeypatch, [3, 4], [2, 0])
    r = get()
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION"
    setup(monkeypatch, [0] * 5, N)
    with TestClient(app) as cl:
        assert cl.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [1, 20, 2, 18, 0], [5] * 5)
    d = get().json()["data"]
    assert d["dispersion"]["verdict"] == "overdispersed" and "USE_LANEY_U" in d["warnings"]
