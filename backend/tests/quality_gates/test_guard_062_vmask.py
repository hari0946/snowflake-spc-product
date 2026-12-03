"""Guardrails item 62: V-mask CUSUM. One test per guardrail: test_g62_<n>."""
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_time_weighted import tabular_cusum, v_mask_cusum
from tests.fakes import FakeRepo
from tests.test_charts_api import Q
from tests.test_cusum import chart, frozen_series

T = pd.date_range("2026-01-01", periods=30, freq="min")


def test_g62_1():
    code = ("import sys; import app.spc.charts_time_weighted as m, app.services.charts; "
            "bad = [n for n in sys.modules if n.split('.')[0] in ('matplotlib', 'PIL', 'plotly', 'bokeh', 'cairo', 'pygame')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".")
    assert out.stdout.strip() == "[]", out.stdout + out.stderr                           # signals never depend on a plotting module
    x = [13.0] * 5 + [16.0] * 6
    r = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    tab = tabular_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    assert r.signal == tab.signal and r.c_plus == tab.c_plus                              # the same numbers as the tabular form: arithmetic, not geometry


def test_g62_2(monkeypatch):
    for k, h in ((0.0, 5.0), (-0.5, 5.0), (0.5, 0.0), (0.5, -1.0), (float("nan"), 5.0)):
        with pytest.raises(ValueError) as e:
            v_mask_cusum([13.0], T[:1], 13.0, 1.0, k, h)
        assert getattr(e.value, "status_code", None) == 400
    row_chart = chart(CUSUM_K=0.0)
    from tests.test_charts_api import frozen_row
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5) | {"SIGMA_METHOD": "cusum_mr"}
    FakeRepo(monkeypatch, values=[13.0] * 6, chart=row_chart, limits=[row])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "view": "vmask"}).status_code == 400


def test_g62_3():
    with pytest.raises(ZeroVariance):
        v_mask_cusum([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0)


def test_g62_4():
    x = [13.0] * 3 + [20.0] * 4 + [13.0] * 4
    r = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0)
    first = next(i for i, s in enumerate(r.signal) if s)
    reset = v_mask_cusum(x, T[:11], 13.0, 1.0, 0.5, 5.0, reset_times=[T[first] + pd.Timedelta(seconds=30)])
    j = first + 1
    assert reset.restarted[j] is True and reset.i[j] == 1 and reset.s[j] == pytest.approx(x[j] - 13.0)       # S restarts at 0 (plus the first deviation)
    assert not any(r.restarted)                                                           # without a recorded reset it never restarts by itself


def test_g62_5():
    rng = np.random.default_rng(1)
    n = 200_000
    x = rng.normal(13.0, 1.0, n)
    t = pd.date_range("2026-01-01", periods=n, freq="s")
    t0 = time.perf_counter()
    r = v_mask_cusum(x, t, 13.0, 1.0, 0.5, 5.0)
    assert time.perf_counter() - t0 < 60 and len(r.s) == n                                # O(n) through the tabular recursion


def test_g62_6(monkeypatch):
    resp = frozen_series(monkeypatch, [13.0, 14.5, float("nan"), 14.0, float("inf"), 13.5])
    d = resp.json()
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
    with pytest.raises(ValueError):
        v_mask_cusum([13.0, float("nan")], T[:2], 13.0, 1.0, 0.5, 5.0)
