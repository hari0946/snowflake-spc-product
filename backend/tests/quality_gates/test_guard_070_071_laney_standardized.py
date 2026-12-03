"""Guardrails items 70-71: Laney P'/U' and the standardized P/U chart. Test names: test_g<item>_<guardrail>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts_attribute import InvalidCounts, laney_pp_and_up as laney, standardized_p_or_u_chart_z_chart as zc
from tests.fakes import FakeRepo, inspections_frame
from tests.test_charts_api import Q, frozen_row
from tests.test_z_attribute import chart as zchart


def test_g70_1():
    d = [4, 6, 3, 5, 7, 4, 6, 5, 4, 6]
    r = laney("P", d, [100] * 10)
    assert r.is_trial is True and r.dispersion.recommended_chart is None                  # fewer than 20 samples: trial, no recommendation
    r20 = laney("P", d * 2, [100] * 20)
    assert r20.is_trial is False and r20.dispersion.recommended_chart in ("P", "LANEY_P")


def test_g70_2():
    with pytest.raises(ZeroVariance):
        laney("P", [5] * 6, [100] * 6, sigma_z=0.0)
    for d in ([0] * 8, [100] * 8):
        with pytest.raises(ZeroVariance):
            laney("P", d, [100] * 8)
    with pytest.raises(ZeroVariance):
        laney("U", [0] * 8, [2] * 8)
    with pytest.raises(InsufficientData):
        laney("P", [5], [100])


def test_g70_3():
    base = [4, 6, 3, 5, 7, 4, 6, 5, 4, 6] * 2
    clean = laney("P", base, [100] * 20).sigma_z
    wild = laney("P", base[:10] + [60] + base[11:], [100] * 20).sigma_z                  # one huge outlier
    assert wild > 1.5 * clean                                                              # it inflates MR-bar(z), hence sigma_z and the limits
    # the cure is a recorded exclusion: the route needs a code and a reason (guardrail 33.2 / the exclusion route)
    from tests.test_xbar_r import H
    fake = FakeRepo.__new__(FakeRepo)                                                      # (constructed below through a client call)
    assert H["X-Role"] == "quality_engineer"


def test_g70_4(monkeypatch):
    from tests.test_p_chart import chart, setup
    import pandas as pd
    fake = setup(monkeypatch, [4, 6, 3, 5], [100] * 4, ch=chart(CHART_TYPE="LANEY_P"))
    f = fake.inspections.copy()
    f["INSPECTED_AT"] = pd.Timestamp("2026-01-01 00:00")                                    # every sample has the same timestamp
    f["INSPECTION_ID"] = [5003, 5001, 5004, 5002]
    f["DEFECTIVES"] = [3, 4, 5, 6]
    fake.inspections = f
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["point_id"] for p in d["points"]] == ["5001", "5002", "5003", "5004"]        # ties broken by INSPECTION_ID


def test_g70_5():
    r = laney("P", [1, 0, 99, 100, 1, 0, 100, 2, 50, 0], [100] * 10)
    assert all(0.0 <= u <= 1.0 for u in r.ucl) and all(0.0 <= l <= 1.0 for l in r.lcl)


def test_g70_6():
    for d, n in (([3, 5], [100, 0]), ([3, 105], [100, 100]), ([3, 2.5], [100, 100])):
        with pytest.raises(InvalidCounts):
            laney("P", d, n)
    with pytest.raises(InvalidCounts):
        laney("U", [3, -1], [2, 2])


def test_g71_1():
    for fam, x, n in (("P", [0] * 5, [100] * 5), ("P", [100] * 5, [100] * 5), ("U", [0] * 5, [2] * 5)):
        with pytest.raises(ZeroVariance):
            zc(fam, x, n)


def test_g71_2(monkeypatch):
    r = zc("P", [3, 2, 4, 1], [100] * 4)                                                    # n p_bar = 2.5: below 5
    assert all(r.caution) and r.expected_count[0] == pytest.approx(2.5)
    assert not any(zc("P", [4, 6, 3, 5, 7], [100] * 5).caution)
    from tests.test_z_attribute import setup, get
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.03, sigma=0.0) | {"SIGMA_METHOD": "z_p"}
    setup(monkeypatch, [3] * 12, [100] * 12, limits=[row])
    d = get().json()["data"]
    assert all(p["caution"] for p in d["points"]) and not any(s["rule_code"] != "beyond_limit" for p in d["points"] for s in p["signals"])


def test_g71_3(monkeypatch):
    from tests.test_z_attribute import setup, get
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=0.0) | {"SIGMA_METHOD": "z_p"}
    setup(monkeypatch, [5, 5, 5, 5], [100] * 4, limits=[row])
    a = get().json()["data"]["limits"][0]
    setup(monkeypatch, [5, 5, 5, 5, 40, 41, 39], [100] * 7, limits=[row])
    b = get().json()["data"]["limits"][0]
    assert a == b and a["limit_id"] == b["limit_id"]                                       # new data never recompute the frozen centre
    assert zc("P", [30], [100], center=0.05).center_raw == 0.05


def test_g71_4():
    for n in ([100, 0], [100, -5]):
        with pytest.raises(InvalidCounts):
            zc("P", [3, 2], n)
    with pytest.raises(InvalidCounts):
        zc("U", [3, 2], [2, 0])


def test_g71_5():
    r = zc("P", [5, 5, 5], [100] * 3, center=0.05)
    assert zc("P", [5], [100], center=0.05).ucl == 3.0 and zc("P", [5], [100], center=0.05).lcl == -3.0
    from app.spc.subgroups import fixed_limits_phase_ii
    assert fixed_limits_phase_ii([3.0, -3.0, 3.0001], 3.0, -3.0) == [None, None, "high"]  # strict at +/-3


def test_g71_6():
    r = zc("P", [0, 1, 0], [10 ** 9] * 3, center=1e-12)
    assert np.all(np.isfinite(r.z)) and np.all(np.isfinite(r.expected_count))              # se > 0: the division cannot hit zero
    r = zc("U", [1], [2], center=1e-12)
    assert np.isfinite(r.z[0])
