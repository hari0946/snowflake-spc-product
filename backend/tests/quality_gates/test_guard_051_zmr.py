"""Guardrails item 51: Short-run chart (Z-MR). One test per guardrail: test_g51_<n>."""
import numpy as np
import pytest

from app.errors import PreconditionFailed
from app.spc.charts_variables import ProductEstimate, product_estimates, short_run_chart_z_mr as zmr
from tests.test_zmr_chart import FROZEN, HIST, series, setup


def test_g51_1(monkeypatch):
    setup(monkeypatch, [53.0, 76.0, 57.0, 30.0], ["A", "B", "A", "C"], HIST, [FROZEN])
    d = series().json()["data"]
    p = d["points"][3]
    assert p["evaluated"] is False and p["z"] is None and p["z_reason_code"] == "NO_BASELINE" and p["signals"] == []      # hollow, not evaluated
    assert d["products_missing_baseline"] == ["C"]


def test_g51_2(monkeypatch):
    setup(monkeypatch, [10.0, 53.0], ["Z", "A"], {**HIST, "Z": {"target": 10, "sigma": 0}}, [FROZEN])
    p = series().json()["data"]["points"]
    assert p[0]["z"] is None and p[0]["z_reason_code"] == "ZERO_VARIANCE"
    est = product_estimates([50.0, 51.0, 49.0, 50.5], ["P"] * 4)                         # four readings, no history: excluded
    assert est["P"].evaluable is False and est["P"].target is None
    assert product_estimates([50.0, 51.0, 49.0, 50.5, 50.2], ["P"] * 5)["P"].evaluable is True
    assert product_estimates([50.0], ["P"], {"P": (50.0, 2.0)})["P"].evaluable is True    # history makes a short run usable


def test_g51_3(monkeypatch):
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], HIST, [])
    lim = series().json()["data"]["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["sigma_method"] == "zmr_by_product"    # the default is the fixed +/-3
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], HIST, [FROZEN])
    lim = series().json()["data"]["limits"][0]
    assert (lim["cl"], lim["ucl"], lim["lcl"]) == (0.0, 3.0, -3.0) and lim["is_trial"] is False


def test_g51_4(monkeypatch):
    est = {"A": ProductEstimate("A", 50.0, 2.0, 10, "by_product", True)}
    r = zmr([53.0, 55.0, 51.0], ["A", None, "A"], est)
    assert r.reason[1] == "NO_PRODUCT" and r.z[1] is None and r.evaluated == [True, False, True] and r.n_no_product == 1
    assert r.mr_z[2] == pytest.approx(abs(0.5 - 1.5))                                    # the rejected reading takes no part in the MR
    setup(monkeypatch, [53.0, 55.0, 51.0], ["A", None, "A"], HIST, [FROZEN])
    d = series().json()["data"]
    assert d["n_rejected_no_product"] == 1 and d["points"][1]["z"] is None


def test_g51_5(monkeypatch):
    setup(monkeypatch, [53.0, 76.0], ["A", "B"], {"A": {"target": None, "sigma": 2}}, [FROZEN])
    with pytest.raises(PreconditionFailed) as e:
        from app import appconfig
        appconfig.get_zmr_historical()
    assert e.value.status_code == 409 and e.value.code == "TARGET_MISSING" and e.value.extra["product_id"] == "A"
