"""Guardrails item 38: X-bar chart with between-subgroup limits. One test per guardrail: test_g38_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts import xbar_r_plot_points
from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as between
from app.spc.prepare import prepare_measurements
from tests.fakes import FakeRepo, chart_row, measurements_frame
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H


def chart(**kw):
    return chart_row(CHART_TYPE="XBAR_BETWEEN", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


def test_g38_1():
    for k in (0, 1, 2):
        with pytest.raises(InsufficientData) as e:
            between([10.0 + i for i in range(k)], [1.0] * k, [5] * k)
        assert e.value.extra["n_required"] == 3
    assert between([10.0, 11.0, 10.5], [1.0, 1.0, 1.0], [5, 5, 5]).is_trial is True
    xs = [10.0 + 0.3 * (i % 4) for i in range(20)]
    assert between(xs, [1.0] * 20, [5] * 20).is_trial is False and between(xs[:19], [1.0] * 19, [5] * 19).is_trial is True


def test_g38_2(monkeypatch):
    with pytest.raises(ZeroVariance):
        between([10.0, 10.0, 10.0, 10.0], [1.0] * 4, [5] * 4)
    FakeRepo(monkeypatch, values=[10.0, 10.1, 9.9, 10.0, 10.0] * 6, chart=chart())            # every subgroup mean is 10.0
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g38_3(monkeypatch):
    for bad in ("median", "", "MR_OF_MEANS"):
        with pytest.raises(ValueError) as e:
            between([10.0, 11.0, 10.5, 10.2], [1.0] * 4, [5] * 4, bad)
        assert e.value.status_code == 400 and "mr_of_means" in e.value.detail
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.2 + (i // 5) * 0.3 for i in range(100)], chart=chart())
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "nonsense"})
    assert r.status_code == 400


def test_g38_4():
    sizes_unequal = between([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [5, 5, 4, 5])
    assert sizes_unequal.ratio_between_to_within is None and sizes_unequal.ratio_reason_code == "UNEQUAL_N"
    assert sizes_unequal.ucl > sizes_unequal.cl > sizes_unequal.lcl                           # the limits are still returned
    zero_range = between([10.0, 11.0, 10.5, 10.8], [0.0] * 4, [5] * 4, r=[0.0] * 4)
    assert zero_range.ratio_between_to_within is None and zero_range.ratio_reason_code == "ZERO_VARIANCE" and zero_range.ucl > zero_range.lcl
    ok = between([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    assert ok.ratio_between_to_within is not None and ok.ratio_reason_code is None


def test_g38_5():
    vals = [10.0 + (i // 5) * 0.5 + (i % 5) * 0.01 for i in range(25)]
    frame = measurements_frame(vals)
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)                   # rows arrive in a random order
    a = xbar_r_plot_points(prepare_measurements(frame, [192], [], "size", 5).frame)
    b = xbar_r_plot_points(prepare_measurements(shuffled, [192], [], "size", 5).frame)
    assert list(a.values) == list(b.values) and list(a.point_ids) == list(b.point_ids)
    ra = between(a.values, a.s, a.n, "mr_of_means", a.r)
    rb = between(b.values, b.s, b.n, "mr_of_means", b.r)
    assert ra.sigma_mr == rb.sigma_mr == pytest.approx(0.5 / 1.128379167, rel=1e-6)           # MR of the means in time order


def test_g38_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.2 + (i // 5) * 0.3 for i in range(100)], chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    assert fake.inserted_limits[0]["sigma_method"] == "mr_of_means" and fake.inserted_limits[0]["constants_version"]
    a = [x for x in fake.audit_log if x["action"] == "LIMITS_FREEZE"]
    assert a and a[0]["actor"] == "alice" and a[0]["details"]["new_limits"]["limit_id"]
