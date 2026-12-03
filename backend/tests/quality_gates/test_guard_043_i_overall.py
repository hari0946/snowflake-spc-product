"""Guardrails item 43: I chart with overall limits. One test per guardrail: test_g43_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc import advisor
from app.spc.charts_variables import i_chart_with_overall_limits as io
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q
from tests.test_i_overall import H, ch, series


def wide(**kw):
    return ch(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"), **kw)


def test_g43_1():
    vals = [10.0 + (i % 5) * 0.3 for i in range(60)]
    assert io(vals[:29]).is_trial is True and io(vals[:30]).is_trial is False
    with pytest.raises(ZeroVariance):
        io([4.0] * 35)


def test_g43_2(monkeypatch):
    step = [10.0 + (i % 3) * 0.1 for i in range(30)] + [14.0 + (i % 3) * 0.1 for i in range(30)]                # a step change in the baseline
    d = series(monkeypatch, step, chart=wide()).json()["data"]
    assert "BASELINE_RUNS_TEST_FAILED" in d["warnings"]
    assert d["trend_check"]["runs_test_failed"] is True and d["trend_check"]["s_inflated"] is True and d["trend_check"]["note"]
    rng = np.random.default_rng(1).normal(10, 1, 60)
    d = series(monkeypatch, rng, chart=wide()).json()["data"]
    assert "BASELINE_RUNS_TEST_FAILED" not in d["warnings"] and d["trend_check"]["s_inflated"] is False


def test_g43_3(monkeypatch):
    assert "trend_check" in SeriesOut.model_fields                                      # the response model carries it
    d = series(monkeypatch, [10.0 + (i % 7) * 0.2 for i in range(40)], chart=wide()).json()["data"]
    assert d["trend_check"] is not None and set(d["trend_check"]) == {"runs_test_failed", "z", "s_inflated", "note"}
    imr = series(monkeypatch, [10.0 + (i % 7) * 0.2 for i in range(40)], chart=chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"))).json()["data"]
    assert imr["trend_check"] is None                                                   # only the overall-limits chart needs it


def test_g43_4():
    noise = pd.DataFrame({"VALUE": np.random.default_rng(3).normal(10, 1, 60), "MEASURED_AT": pd.date_range("2026-01-01", periods=60, freq="min"),
                          "SUBGROUP_KEY": [None] * 60, "MACHINE_ID": "M1", "PRODUCT_ID": "P1"})
    profile = advisor.build_data_profile(noise)
    for rule in advisor.ADVICE_RULES:
        if "I_OVERALL" in getattr(rule, "chart_types", ()):
            assert not rule.predicate(profile), rule.rule_id                           # never offered for independent data
    assert advisor.advise(profile)["recommendations"] == [] or all("I_OVERALL" not in str(r) for r in advisor.advise(profile)["recommendations"])


def test_g43_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(60)], chart=wide())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and r.json()["data"]["sigma_method"] == "overall"
    from tests.test_charts_api import frozen_row
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.8, sigma=1.4) | {"SIGMA_METHOD": "overall"}
    fake = FakeRepo(monkeypatch, values=[10.0] * 5 + [30.0] + [10.0] * 5, chart=wide(), limits=[row])
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a)               # a retry stores nothing twice


def test_g43_6(monkeypatch):
    vals = [10.0, 11.0, float("nan"), 12.0, float("inf"), 10.5, 11.5] * 5
    d = series(monkeypatch, vals, chart=wide()).json()
    assert d["meta"]["n_null"] == 10 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
