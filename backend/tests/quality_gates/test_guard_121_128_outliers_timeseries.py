"""Guardrails items 121-128: Grubbs, Dixon, modified z, ACF, Ljung-Box, Durbin-Watson, runs, Mann-Kendall. Names: test_g<item>_<k>."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InsufficientData
from app.main import app
from app.spc import charts_variables as cv
from app.spc import distribution_checks as dc
from tests.fakes import FakeRepo, measurements_frame

RNG = np.random.default_rng(7)
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
WIN = {"from": Q["from"], "to": Q["to"]}
N40 = list(RNG.normal(10, 1, 40))
WITH_OUTLIER = N40 + [30.0]


def get(path, params=None):
    with TestClient(app) as c:
        return c.get("/api/v1/parameters/1" + path, params={**Q, **(params or {})})


def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1/analysis" + path, json=body)


def setup(monkeypatch, values):
    return FakeRepo(monkeypatch, values=list(values))


# ---------------------------------------------------------------- 121 Grubbs
def test_g121_1(monkeypatch):
    r = dc.grubbs_outlier_test([5.0] * 10)
    assert r["valid"] is False and r["g"] is None and r["is_outlier"] is False
    setup(monkeypatch, [1.0, 2.0])
    assert post("/outliers/grubbs", {"param_id": 1, "window": WIN}).status_code == 422
    low = dc.grubbs_outlier_test([1.0, 1.1, 0.9, 1.0, 5.0])
    assert "low power" in low["note"]


def test_g121_2(monkeypatch):
    fake = setup(monkeypatch, WITH_OUTLIER)
    r = post("/outliers/grubbs", {"param_id": 1, "window": WIN})
    assert r.status_code == 200 and r.json()["data"]["is_outlier"] is True
    assert fake.exclusion_calls == [] and fake.exclusion_reasons == {}


def test_g121_3(monkeypatch):
    setup(monkeypatch, WITH_OUTLIER)
    for a in (0, 1, -0.1, 1.5):
        assert post("/outliers/grubbs", {"param_id": 1, "window": WIN, "alpha": a}).status_code == 400
        with pytest.raises(BadArgument):
            dc.grubbs_outlier_test(WITH_OUTLIER, alpha=a)


def test_g121_4(monkeypatch):
    setup(monkeypatch, WITH_OUTLIER)
    assert post("/outliers/grubbs", {"param_id": 1, "window": WIN, "sides": "sideways"}).status_code == 400
    up = post("/outliers/grubbs", {"param_id": 1, "window": WIN, "sides": "upper"}).json()["data"]
    lo = post("/outliers/grubbs", {"param_id": 1, "window": WIN, "sides": "lower"}).json()["data"]
    assert up["sides"] == "upper" and up["is_outlier"] is True and lo["is_outlier"] is False
    two = dc.grubbs_outlier_test(WITH_OUTLIER)
    one = dc.grubbs_outlier_test(WITH_OUTLIER, sides="upper")
    assert one["g_critical"] < two["g_critical"]                      # one-sided uses alpha / n
    with pytest.raises(BadArgument):
        dc.grubbs_outlier_test(WITH_OUTLIER, sides="left")


def test_g121_5(monkeypatch):
    setup(monkeypatch, N40[:20] + [float("nan"), float("inf")] + N40[20:] + [30.0])
    r = post("/outliers/grubbs", {"param_id": 1, "window": WIN})
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 41
    with pytest.raises(BadArgument):
        dc.grubbs_outlier_test([1.0, float("nan"), 2.0, 3.0])


# ---------------------------------------------------------------- 122 Dixon
def test_g122_1():
    r = dc.dixon_s_q_test([4.0, 4.0, 4.0, 4.0])
    assert r["valid"] is False and r["q"] is None


def test_g122_2():
    r = dc.dixon_s_q_test([1.0, 1.0, 5.0, 5.2, 5.3, 9.0, 9.0])
    assert r["q"] == 0 and "mask" in r["note"]
    t = dc.dixon_s_q_test([1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 5.0])
    assert "mask" in t["note"] and t["q"] == 0


def test_g122_3():
    for v in ([], [1.0], [1.0, 2.0], list(range(31))):
        with pytest.raises(BadArgument):
            dc.dixon_s_q_test(v)
    with TestClient(app) as c:
        assert c.post("/api/v1/analysis/outliers/dixon", json={"values": [1, 2]}).status_code == 400
        assert c.post("/api/v1/analysis/outliers/dixon", json={"values": list(range(31))}).status_code == 400
        assert c.post("/api/v1/analysis/outliers/dixon", json={"values": []}).status_code == 400


def test_g122_4(monkeypatch):
    fake = setup(monkeypatch, [10.0, 10.1, 9.9, 10.2, 10.0, 25.0])
    r = post("/outliers/dixon", {"param_id": 1, "window": WIN})
    assert r.status_code == 200 and r.json()["data"]["is_outlier"] is True
    assert fake.exclusion_calls == [] and fake.exclusion_reasons == {}


def test_g122_5():
    with pytest.raises(BadArgument):
        dc.dixon_s_q_test([1, 2, 3, 4, 20], alpha=0.01)
    with TestClient(app) as c:
        assert c.post("/api/v1/analysis/outliers/dixon", json={"values": [1, 2, 3, 4, 20], "alpha": 0.10}).status_code == 400
        assert c.post("/api/v1/analysis/outliers/dixon", json={"values": [1, 2, 3, 4, 20], "alpha": 0.05}).status_code == 200


def test_g122_6(monkeypatch):
    setup(monkeypatch, [10.0, 10.1, float("nan"), 9.9, 10.2, float("inf"), 10.0, 25.0])
    r = post("/outliers/dixon", {"param_id": 1, "window": WIN})
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 6
    with pytest.raises(BadArgument):
        dc.dixon_s_q_test([1.0, float("nan"), 2.0, 3.0])


# ---------------------------------------------------------------- 123 modified z
def test_g123_1():
    mad0 = dc.modified_z_score([5.0] * 7 + [5.0, 5.0, 9.0, 5.0])
    assert mad0["mad"] == 0 and mad0["scale_used"] == "mean_ad" and mad0["n_flagged"] >= 1
    same = dc.modified_z_score([5.0] * 12)
    assert same["scale_used"] is None and same["n_flagged"] == 0 and same["points"] == [] and same["reason_code"] == "ALL_IDENTICAL"


def test_g123_2(monkeypatch):
    with pytest.raises(InsufficientData):
        dc.modified_z_score([1.0] * 9)
    setup(monkeypatch, N40[:9])
    assert get("/outliers/modified-z").status_code == 422


def test_g123_3(monkeypatch):
    setup(monkeypatch, N40)
    for t in (2.9, 5.1, 0, 100):
        assert get("/outliers/modified-z", {"threshold": t}).status_code == 400
        with pytest.raises(BadArgument):
            dc.modified_z_score(N40, threshold=t)
    assert get("/outliers/modified-z", {"threshold": 3.0}).status_code == 200
    assert get("/outliers/modified-z", {"threshold": 5.0}).status_code == 200


def test_g123_4(monkeypatch):
    skewed = list(RNG.lognormal(0, 1, 60))
    setup(monkeypatch, skewed)
    d = get("/outliers/modified-z").json()["data"]
    assert d["skewness"] > 0.5 and "n_flagged" in d


def test_g123_5(monkeypatch):
    fake = setup(monkeypatch, WITH_OUTLIER)
    d = get("/outliers/modified-z").json()["data"]
    assert d["n_flagged"] >= 1
    assert fake.exclusion_calls == [] and fake.exclusion_reasons == {}


def test_g123_6(monkeypatch):
    setup(monkeypatch, N40[:10] + [float("nan"), float("inf")] + N40[10:])
    r = get("/outliers/modified-z")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 40
    with pytest.raises(BadArgument):
        dc.modified_z_score(N40[:12] + [float("nan")])


# ---------------------------------------------------------------- 124 ACF
def test_g124_1(monkeypatch):
    with pytest.raises(InsufficientData):
        dc.autocorrelation_function(N40[:29])
    setup(monkeypatch, N40[:10])
    assert get("/autocorrelation").status_code == 422


def test_g124_2(monkeypatch):
    r = dc.autocorrelation_function([3.0] * 40)
    assert r["valid"] is False and r["reason_code"] == "ZERO_VARIANCE" and r["lags"] == [] and r["r1"] is None
    setup(monkeypatch, [3.0] * 40)
    d = get("/autocorrelation")
    assert d.status_code == 200 and d.json()["data"]["valid"] is False and d.json()["data"]["reason_code"] == "ZERO_VARIANCE"


def test_g124_3():
    base = np.datetime64("2026-01-01T00:00:00")
    t = [base + np.timedelta64(int(s), "s") for s in np.cumsum(np.where(np.arange(40) % 7 == 0, 5000, 10))]
    r = dc.autocorrelation_function(N40, times=t)
    assert r["sampling_regular"] is False
    ok = dc.autocorrelation_function(N40, times=[base + np.timedelta64(60 * i, "s") for i in range(40)])
    assert ok["sampling_regular"] is True


def test_g124_4(monkeypatch):
    trend = list(np.arange(60) * 0.5 + RNG.normal(0, 0.3, 60))
    r = dc.autocorrelation_function(trend)
    assert r["trend_detected"] is True and r["r1"] > 0.5
    setup(monkeypatch, trend)
    d = get("/autocorrelation").json()["data"]
    assert d["trend_detected"] is True and "inflated" in d["note"]


def test_g124_5(monkeypatch):
    setup(monkeypatch, N40[:20] + [float("nan"), float("inf")] + N40[20:] + N40[:5])
    r = get("/autocorrelation")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 45
    with pytest.raises(BadArgument):
        dc.autocorrelation_function(N40[:35] + [float("nan")])


# ---------------------------------------------------------------- 125 Ljung-Box
def test_g125_1(monkeypatch):
    with pytest.raises(InsufficientData):
        dc.ljung_box_test(N40[:29])
    setup(monkeypatch, N40)
    for lags in (0, 40, 41):
        assert get("/independence-test", {"lags": lags}).status_code == 400
    assert get("/independence-test", {"lags": 5, "fitted_params": 5}).status_code == 400
    assert get("/independence-test", {"lags": 5, "fitted_params": 7}).status_code == 400
    setup(monkeypatch, N40[:10])
    assert get("/independence-test").status_code == 422


def test_g125_2():
    trend = list(np.arange(60) * 0.4 + RNG.normal(0, 0.3, 60))
    r = dc.ljung_box_test(trend)
    assert r["reject"] is True and r["trend_detected"] is True and "trend" in r["note"]
    white = dc.ljung_box_test(RNG.normal(0, 1, 100))
    assert white["trend_detected"] is False


def test_g125_3():
    big = RNG.normal(0, 1, 50_000)
    r = dc.ljung_box_test(big)
    assert "r1" in r and abs(r["r1"]) < 0.05


def test_g125_4():
    from scipy import stats
    r = dc.ljung_box_test(N40, h=5)
    assert r["p_value"] == pytest.approx(float(stats.chi2.sf(r["q"], 5)), rel=1e-12)
    import inspect
    assert "chi2.sf" in inspect.getsource(dc.ljung_box_test)


def test_g125_5(monkeypatch):
    setup(monkeypatch, N40[:20] + [float("nan"), float("inf")] + N40[20:])
    r = get("/independence-test")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 40
    with pytest.raises(BadArgument):
        dc.ljung_box_test(N40[:35] + [float("inf")])


# ---------------------------------------------------------------- 126 Durbin-Watson
def test_g126_1():
    r = dc.durbin_watson([0.0] * 20)
    assert r["valid"] is False and r["d"] is None and r["reason_code"] == "PERFECT_FIT" and r["verdict"] is None


def test_g126_2():
    r = dc.durbin_watson(list(RNG.normal(0, 1, 10)))
    assert r["d"] is not None and r["verdict"] is None and "n < 15" in r["note"]
    big = dc.durbin_watson(list(RNG.normal(0, 1, 40)))
    assert big["verdict"] == "inconclusive"


def test_g126_3():
    base = np.datetime64("2026-01-01T00:00:00")
    t = [base + np.timedelta64(int(s), "s") for s in np.cumsum(np.where(np.arange(30) % 5 == 0, 9000, 10))]
    e = list(RNG.normal(0, 1, 30))
    assert dc.durbin_watson(e, times=t)["sampling_regular"] is False
    assert dc.durbin_watson(e, times=[base + np.timedelta64(60 * i, "s") for i in range(30)])["sampling_regular"] is True


def test_g126_4():
    e = list(RNG.normal(0, 1, 40))
    r = dc.durbin_watson(e, lagged_dependent=True)
    assert r["verdict"] is None and r["d"] is not None and "lagged dependent" in r["note"]
    assert dc.durbin_watson(e)["verdict"] == "inconclusive"


def test_g126_5():
    for bad in (float("nan"), float("inf")):
        with pytest.raises(BadArgument):
            dc.durbin_watson([1.0, bad, 2.0, 3.0])


# ---------------------------------------------------------------- 127 runs test
def test_g127_1(monkeypatch):
    r = dc.runs_test([1.0] * 20 + [0.0] * 12)
    assert r["valid"] is False and r["reason_code"] == "ONE_SIDED" and r["p_value"] is None
    allmed = dc.runs_test([4.0] * 15)
    assert allmed["valid"] is False and allmed["reason_code"] == "ALL_ON_MEDIAN" and allmed["p_value"] is None
    with pytest.raises(InsufficientData):
        dc.runs_test(list(range(9)))
    setup(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert get("/runs-test").status_code == 422
    setup(monkeypatch, [4.0] * 15)
    d = get("/runs-test")
    assert d.status_code == 200 and d.json()["data"]["valid"] is False


def test_g127_2():
    r = dc.runs_test(N40)
    assert r["variance"] > 0 and np.isfinite(r["z"])
    import inspect
    assert "var > 0" in inspect.getsource(dc.runs_test)


def test_g127_3(monkeypatch):
    alt = [1.0, 9.0] * 10
    f = setup(monkeypatch, alt)
    ordered = get("/runs-test").json()["data"]
    df = measurements_frame(alt, first_id=1000)
    f.frame_override = df.iloc[::-1].reset_index(drop=True)                 # arrives newest first
    shuffled = get("/runs-test").json()["data"]
    assert shuffled["runs"] == ordered["runs"] == 20


def test_g127_4():
    for x in (N40, list(np.arange(30.0)), [1.0, 9.0] * 10, list(RNG.normal(0, 1, 50))):
        z, _ = cv.runs_test_median(x)
        assert z == pytest.approx(dc.runs_test(x)["z"], rel=1e-12)


def test_g127_5(monkeypatch):
    setup(monkeypatch, N40[:20] + [float("nan"), float("inf")] + N40[20:])
    r = get("/runs-test")
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 40
    with pytest.raises(BadArgument):
        dc.runs_test(N40[:15] + [float("nan")])


# ---------------------------------------------------------------- 128 Mann-Kendall
def test_g128_1():
    r = dc.mann_kendall_trend_test([5.0] * 12)
    assert r["s"] == 0 and r["var_s"] == 0 and r["z"] == 0 and r["p_value"] == 1.0 and r["direction"] == "none"
    r2 = dc.mann_kendall_trend_test([5.0] * 8)
    assert r2["p_value"] == 1.0


def test_g128_2(monkeypatch):
    with pytest.raises(InsufficientData):
        dc.mann_kendall_trend_test(list(range(7)))
    setup(monkeypatch, N40[:7])
    assert get("/trend-test").status_code == 422


def test_g128_3(monkeypatch):
    with pytest.raises(BadArgument):
        dc.mann_kendall_trend_test(N40, seasonal=True)
    setup(monkeypatch, N40)
    r = get("/trend-test", {"seasonal": "true"})
    assert r.status_code == 400 and "seasonal" in r.json()["detail"]
    assert get("/trend-test").status_code == 200


def test_g128_4(monkeypatch):
    f = setup(monkeypatch, list(np.arange(20.0)))
    f.frame_override = measurements_frame(list(np.arange(20.0)), first_id=1000).iloc[::-1].reset_index(drop=True)
    d = get("/trend-test").json()["data"]
    assert d["direction"] == "rising" and d["s"] == 190
    base = np.datetime64("2026-01-01T00:00:00")
    t = [base + np.timedelta64(int(s), "s") for s in np.cumsum(np.where(np.arange(20) % 6 == 0, 9000, 10))]
    irr = dc.mann_kendall_trend_test(list(np.arange(20.0)), times=t)
    assert irr["sampling_regular"] is False and "irregular" in irr["note"]


def test_g128_5():
    x = RNG.normal(0, 1, 200_000)
    t0 = time.perf_counter()
    r = dc.mann_kendall_trend_test(x)
    assert time.perf_counter() - t0 < 20 and r["sen_approximate"] is True and r["n"] == 200_000
    small = dc.mann_kendall_trend_test(N40)
    assert small["sen_approximate"] is False
    # the large-n S agrees with the pair-matrix S
    y = RNG.normal(0, 1, 800) + np.arange(800) * 0.01
    exact = dc.mann_kendall_trend_test(y)["s"]
    assert dc._mk_s_large(y) == exact
