import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_attribute import laney_pp_and_up as lp
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
D, N = [4, 6, 3, 5, 7], [100] * 5


def test_p_prime_row_example():
    r = lp("P", D, N)
    assert_close(r.center, 0.05)
    assert_close(np.sqrt(0.05 * 0.95 / 100), 0.021794)
    for got, want in zip(r.z, [-0.4588, 0.4588, -0.9177, 0.0, 0.9177]):
        assert_close(got, want)
    assert_close(np.mean(np.abs(np.diff(r.z))), 1.0324)
    assert_close(r.sigma_z, 0.9149)
    assert abs(r.sigma_z - 1.0324 / 1.128) > 1e-4                         # 0.9152 with the rounded 1.128
    assert_close(3 * r.sigma_z * 0.021794, 0.0598)
    assert_close(r.ucl[0], 0.1098)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0] is True
    d = r.dispersion
    assert_close(d.chi2, 2.1053) and d.df == 4
    assert_close(d.chi2_low, 0.7107)
    assert_close(d.chi2_high, 9.4877)
    assert d.verdict == "binomial_ok" and d.recommended_chart is None and r.is_trial is True       # k = 5 < 20


def test_recommendation_from_20_samples():
    rng = np.random.default_rng(1)
    over = lp("P", list(rng.binomial(100, rng.uniform(0.02, 0.12, 25))), [100] * 25)
    assert over.dispersion.verdict == "overdispersed" and over.dispersion.recommended_chart == "LANEY_P" and over.is_trial is False
    ok = lp("P", list(rng.binomial(100, 0.05, 25)), [100] * 25)
    assert ok.dispersion.verdict == "binomial_ok" and ok.dispersion.recommended_chart == "P"
    under = lp("P", [4, 6] * 10, [100] * 20)
    assert under.dispersion.verdict == "underdispersed" and under.dispersion.recommended_chart == "LANEY_P"


def test_u_prime():
    c, n = [6, 9, 4, 10, 5], [2, 3, 2, 3, 2]
    r = lp("U", c, n)
    ub = 34 / 12
    z = [(ci / ni - ub) / np.sqrt(ub / ni) for ci, ni in zip(c, n)]
    assert r.z == pytest.approx(z) and r.sigma_z == pytest.approx(np.mean(np.abs(np.diff(z))) / 1.1283791670955126)
    assert r.ucl[0] == pytest.approx(ub + 3 * r.sigma_z * np.sqrt(ub / 2))
    assert r.lcl[0] == pytest.approx(max(0.0, ub - 3 * r.sigma_z * np.sqrt(ub / 2))) and r.lcl_is_clamped[0] == (ub - 3 * r.sigma_z * np.sqrt(ub / 2) < 0)
    assert lp("U", [1, 20, 2, 18, 0, 25, 3, 19, 1, 22, 2, 17, 0, 21, 1, 23, 2, 18, 1, 20], [5] * 20).dispersion.recommended_chart == "LANEY_U"


def test_clamp_to_one_and_frozen_inputs():
    r = lp("P", [9], [10], center=0.9, sigma_z=2.0)
    assert r.ucl == [1.0]
    r = lp("P", [30], [100], center=0.05, sigma_z=0.9149)
    assert r.z[0] > 3 and r.ucl[0] == pytest.approx(0.05 + 3 * 0.9149 * 0.021794, abs=1e-4)


def test_edges():
    with pytest.raises(ZeroVariance):
        lp("P", [5, 5, 5], [100] * 3)                          # all z equal -> sigma_z = 0
    with pytest.raises(ZeroVariance):
        lp("P", [0, 0], [100, 100])
    with pytest.raises(ZeroVariance):
        lp("U", [0, 0], [2, 3])
    with pytest.raises(InsufficientData):
        lp("P", [5], [100])
    with pytest.raises(ValueError):
        lp("X", [1], [1])


def chart(fam="P", **kw):
    base = dict(CHART_TYPE=f"LANEY_{fam}", SUBGROUP_MODE="column", RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:05"))
    return chart_row(**{**base, **kw})


def setup(monkeypatch, x, n, fam="P", limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=chart(fam), limits=limits or [])
    fake.inspections = inspections_frame(x if fam == "P" else [0] * len(x), n, defects=None if fam == "P" else x)


def get():
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_trial_series_p(monkeypatch):
    setup(monkeypatch, D + [20], N + [100])
    r = get()
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    lim = d["limits"][0]
    assert lim["center"] == pytest.approx(0.05) and lim["sigma_z"] == pytest.approx(0.9149, abs=1e-4) and lim["is_trial"] is True
    assert d["points"][0]["ucl"] == pytest.approx(0.1098, abs=1e-4) and d["points"][0]["n"] == 100
    assert d["dispersion"]["chi2_low"] == pytest.approx(0.7107, abs=1e-4) and d["dispersion"]["recommended_chart"] is None
    assert all(p["signals"] == [] for p in d["points"])


def test_frozen_signals_use_sigma_z(monkeypatch):
    setup(monkeypatch, D + [10, 12], N + [100, 100])
    with TestClient(app) as c:
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    fd = f.json()["data"]
    assert f.status_code == 201 and fd["sigma_method"] == "laney" and fd["sigma"] == pytest.approx(0.9149, abs=1e-4)
    assert fd["cl"] == pytest.approx(0.05) and fd["ucl"] == pytest.approx(0.1098, abs=1e-4)
    row = frozen_row("2026-01-01 00:05", None, 1, cl=0.05, sigma=0.9149148)
    row.update(UCL=0.1098, LCL=0.0, N_POINTS=5, SIGMA_METHOD="laney")
    setup(monkeypatch, D + [10, 12], N + [100, 100], limits=[row])
    p = get().json()["data"]["points"]
    assert [bool(x["signals"]) for x in p[5:]] == [False, True]               # 0.10 is inside the UCL 0.1098, 0.12 is above it


def test_u_prime_series(monkeypatch):
    setup(monkeypatch, [6, 9, 4, 10, 5, 3], [2, 3, 2, 3, 2, 2], fam="U")
    d = get().json()["data"]
    assert d["points"][0]["units"] == 2 and d["points"][0]["defects"] == 6 and d["limits"][0]["center"] == pytest.approx(34 / 12)
    assert d["dispersion"]["verdict"] == "poisson_ok" and d["points"][0]["ucl"] > d["points"][0]["lcl"] >= 0.0


def test_errors(monkeypatch):
    setup(monkeypatch, [5, 5, 5, 5, 5], [100] * 5)
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["code"] == "ZERO_VARIANCE"
    setup(monkeypatch, [3, 12], [100, 10])
    assert get().status_code == 400
