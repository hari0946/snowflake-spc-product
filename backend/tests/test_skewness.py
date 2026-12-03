import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import SKEW_HINT, classify_skewness, skewness
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E
from tests.helpers import assert_close

TOL = 1e-4  # the TEST line's absolute tolerance
URL = "/api/v1/parameters/1/stats/skewness"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def g1_by_definition(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = x.std(ddof=1)
    return n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / s) ** 3)


def sample_with_skew(n, shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n) if shape == "sym" else rng.exponential(size=n)


# ---- pure function: the TEST line ----

def test_sample_e_step_by_step():
    x = SAMPLE_E
    z = (x - x.mean()) / x.std(ddof=1)
    assert len(x) == 9
    assert_close(x.mean(), 12.8889, TOL)
    assert_close(x.std(ddof=1), 3.0185, TOL)
    assert_close(float((z ** 3).sum()), 11.9742, TOL)
    assert_close(9 / 56 * float((z ** 3).sum()), 1.9244, TOL)
    r = skewness(x)
    assert r.n == 9
    assert_close(r.skewness, 1.9244, TOL)
    assert_close(r.skewness, g1_by_definition(x), 1e-12)


def test_boundary_1_2_3_is_zero():
    r = skewness([1, 2, 3])
    assert_close(r.skewness, 0.0, TOL) and str(r.skewness) == "0.0"


# ---- the formula and standard error ----

@pytest.mark.parametrize("x", [SAMPLE_A, SAMPLE_C, SAMPLE_E, np.random.default_rng(5).exponential(size=45)])
def test_matches_adjusted_fisher_pearson(x):
    assert_close(skewness(x).skewness, g1_by_definition(x), 1e-12)
    assert_close(skewness(x).skewness, float(stats.skew(x, bias=False)), 1e-9)        # Excel SKEW / Minitab


@pytest.mark.parametrize("n", [3, 9, 30, 100])
def test_standard_error_formula(n):
    x = np.random.default_rng(n).normal(size=n)
    assert_close(skewness(x).std_error, math.sqrt(6 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))), 1e-12)


def test_standard_error_hand_value_for_n_10():
    # sqrt(6 * 10 * 9 / (8 * 11 * 13)) = sqrt(540 / 1144) = 0.6870
    assert_close(skewness(np.arange(10.0) ** 2).std_error, 0.6870, TOL)


def test_sign_follows_the_tail():
    assert skewness([1, 1, 1, 2, 10]).skewness > 0 and skewness([-10, -2, -1, -1, -1]).skewness < 0


# ---- edge cases ----

def test_n_below_three_is_insufficient():
    for v, found in (([], 0), ([1.0], 1), ([1.0, 2.0], 2)):
        with pytest.raises(InsufficientData) as e:
            skewness(v)
        assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (found, 3)


def test_zero_variance_is_null_with_reason():
    r = skewness([4.0, 4.0, 4.0, 4.0])
    assert r.skewness is None and r.std_error is None and r.classification is None
    assert r.reason_code == "ZERO_VARIANCE" and r.hint == SKEW_HINT           # n < 30
    big = skewness([4.0] * 40)
    assert big.skewness is None and big.reason_code == "ZERO_VARIANCE" and big.hint is None and big.classification is None


def test_below_30_value_is_returned_but_not_classified():
    r = skewness(SAMPLE_E)
    assert r.skewness is not None and r.classification is None and r.hint == "too few readings to judge shape"
    assert r.reason_code is None
    r29 = skewness(sample_with_skew(29, "exp"))
    assert r29.classification is None and r29.hint == SKEW_HINT


def test_at_30_readings_classification_starts_and_hint_goes():
    r = skewness(sample_with_skew(30, "exp"))
    assert r.classification is not None and r.hint is None


@pytest.mark.parametrize("g1,expected", [(0.0, "symmetric"), (0.4999, "symmetric"), (-0.4999, "symmetric"),
                                         (0.5, "moderate"), (-0.7, "moderate"), (1.0, "moderate"),
                                         (1.0001, "strong"), (-2.5, "strong")])
def test_classification_thresholds(g1, expected):
    assert classify_skewness(g1) == expected


def test_real_data_classes():
    assert skewness(sample_with_skew(200, "sym", 1)).classification == "symmetric"
    assert skewness(sample_with_skew(200, "exp", 2)).classification == "strong"      # exponential skew is about 2


def test_large_offset_small_spread_keeps_the_shape():
    x = np.array([-0.003, -0.001, 0.0, 0.001, 0.010])
    assert_close(skewness(1_000_000.0 + x).skewness, skewness(x).skewness, 1e-6)


# ---- route ----

def test_route_sample_e(monkeypatch):
    r = get(monkeypatch, SAMPLE_E)
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["n"] == 9 and d["classification"] is None and d["hint"] == "too few readings to judge shape"
    assert d["reason_code"] is None
    assert_close(d["skewness"], 1.9244, TOL)
    assert_close(d["std_error"], math.sqrt(6 * 9 * 8 / (7 * 10 * 12)), 1e-12)
    assert set(d) == {"n", "skewness", "std_error", "classification", "hint", "reason_code", "max_abs_z"}
    assert (m["n_used"], m["n_excluded"], m["n_null"]) == (9, 0, 0)


def test_route_boundary_and_zero_variance(monkeypatch):
    assert get(monkeypatch, [1, 2, 3]).json()["data"]["skewness"] == 0.0
    d = get(monkeypatch, [5, 5, 5, 5]).json()["data"]
    assert d["skewness"] is None and d["reason_code"] == "ZERO_VARIANCE" and d["std_error"] is None


def test_route_classified_at_30_plus(monkeypatch):
    d = get(monkeypatch, sample_with_skew(60, "exp", 4).tolist()).json()["data"]
    assert d["classification"] in {"moderate", "strong"} and d["hint"] is None


def test_route_n_below_three_is_422(monkeypatch):
    r = get(monkeypatch, [1.0, 2.0])
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (2, 3)
    assert get(monkeypatch, []).status_code == 422


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_E)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and missing in r.json()["detail"]


def test_route_errors(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_E)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/skewness", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
