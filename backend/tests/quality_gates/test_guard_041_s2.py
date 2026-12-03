"""Guardrails item 41: S2 (variance) chart. One test per guardrail: test_g41_<n>."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app import appconfig
from app.errors import InvalidInput, LimitsInconsistent, ZeroVariance
from app.main import app
from app.spc.charts_variables import s2_variance_chart
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_E
from tests.test_charts_api import Q, frozen_row


def chart(**kw):
    base = dict(CHART_TYPE="S2", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def test_g41_1():
    with pytest.raises(InvalidInput):
        s2_variance_chart([float("nan")] * 3, [1, 1, 1])
    with pytest.raises(ZeroVariance):
        s2_variance_chart([0.0, 0.0, 0.0], [5, 5, 5])


def test_g41_2(monkeypatch):
    skew = list(SAMPLE_E) + list(SAMPLE_E) + list(SAMPLE_E)[:1]                      # 19 readings, subgroups of 5 share the outlier pattern
    vals = [10.0, 10.5, 9.8, 10.2, 10.1] * 3 + [10.0, 10.1, 9.9, 10.0, 31.0] * 3 + [10.0, 10.2, 9.9, 10.1, 10.0] * 3
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.1, sigma=0.3) | {"SIGMA_METHOD": "s2_chi2"}
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["normality_warning"] is True
    rng = np.random.default_rng(2).normal(10, 1, 100)
    FakeRepo(monkeypatch, values=rng, chart=chart(), limits=[row])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-12-31T00:00:00Z"}).json()["data"]["normality_warning"] is False


def test_g41_3(monkeypatch):
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: np.full(np.shape(df), np.nan) if np.ndim(df) else float("nan"))
    r = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    assert r.ucl is None and r.lcl is None and r.reason_code == "QUANTILE_UNDEFINED" and r.point_ucl == [None] * 4
    monkeypatch.undo()
    ok = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    assert ok.reason_code is None and ok.ucl > ok.cl > ok.lcl > 0


def test_g41_4(monkeypatch):
    for v in ([0.5, 1.0, 1.5], [1.0, 1.2, 0.9, 1.1], [0.01, 0.02, 0.03, 0.02]):
        for n in (2, 5, 12):
            r = s2_variance_chart(v, [n] * len(v))
            assert 0.0 <= r.lcl < r.cl < r.ucl
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: np.ones(np.shape(df)) * 5.0 if np.ndim(df) else 5.0)   # equal quantiles: UCL == LCL
    with pytest.raises(LimitsInconsistent) as e:
        s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    assert e.value.status_code == 500 and e.value.code == "LIMITS_INCONSISTENT" and set(e.value.body()) == {"code", "detail"}


def test_g41_5(monkeypatch):
    base = {"GOOD_QUALITY_CODES": [192]}
    monkeypatch.setenv("APP_CONFIG", json.dumps(base))
    assert appconfig.get_s2_alpha() == 0.0027
    for bad in (0, 1, -0.1, 1.5, "x", None, True):
        monkeypatch.setenv("APP_CONFIG", json.dumps({**base, "S2_ALPHA": bad}))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_s2_alpha()
    monkeypatch.setenv("APP_CONFIG", json.dumps({**base, "S2_ALPHA": 0.05}))
    wide = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps(base))
    tight = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    assert wide.alpha == 0.05 and tight.alpha == 0.0027 and wide.ucl < tight.ucl                         # the limits follow the configured alpha
