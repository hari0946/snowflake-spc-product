import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.basic_stats import mode
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_A, SAMPLE_C, SAMPLE_E

URL = "/api/v1/parameters/1/stats/mode"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})}), fake


# ---- pure function: the TEST line (tolerance: exact) ----

def test_sample_a_counts_and_ties():
    vals, counts = np.unique(SAMPLE_A, return_counts=True)
    assert dict(zip(vals.tolist(), counts.tolist())) == {11: 1, 12: 2, 13: 2, 14: 2, 15: 2, 16: 1}
    r = mode(SAMPLE_A)
    assert r.modes == [12.0, 13.0, 14.0, 15.0]
    assert r.mode_count == 2 and r.mode_share == 0.2 and r.n_distinct == 6 and r.n == 10
    assert r.is_multimodal is True and r.display_mode == 12.0


def test_boundary_all_distinct_has_no_mode():
    r = mode([1, 2, 3])
    assert r.modes == [] and r.display_mode is None and r.is_multimodal is False
    assert (r.mode_count, r.mode_share, r.n_distinct) == (0, 0.0, 3)


# ---- other edge cases ----

def test_all_identical_is_one_mode_with_share_one():
    r = mode([4.2] * 5)
    assert r.modes == [4.2] and r.mode_share == 1.0 and r.mode_count == 5 and r.is_multimodal is False
    assert r.display_mode == 4.2 and r.n_distinct == 1


def test_single_reading_has_no_mode():
    assert mode([7.25]).modes == []


def test_single_clear_mode_and_ties_sorted_ascending():
    r = mode(SAMPLE_E)                      # counts: 11 x2, 12 x3, everything else x1
    assert r.modes == [12.0] and r.mode_count == 3 and r.is_multimodal is False
    assert mode([5, 3, 3, 5, 1, 1]).modes == [1.0, 3.0, 5.0]


def test_sample_c_has_no_mode():
    assert mode(SAMPLE_C).modes == []


def test_empty_and_invalid():
    with pytest.raises(InsufficientData) as e:
        mode([])
    assert (e.value.extra["n_found"], e.value.extra["n_required"]) == (0, 1)
    with pytest.raises(ValueError):
        mode([1.0, float("nan")])
    with pytest.raises(ValueError):
        mode([[1.0]])


# ---- rounding to RESOLUTION ----

def test_values_are_grouped_after_rounding_to_resolution():
    r = mode([1.04, 1.06, 1.1, 2.0], resolution=0.1)       # -> 1.0, 1.1, 1.1, 2.0
    assert r.modes == [1.1] and r.mode_count == 2 and r.n_distinct == 3 and r.resolution_applied is True


def test_exact_halves_round_away_from_zero():
    assert mode([0.25, 0.25], resolution=0.1).modes == [0.3]
    assert mode([-0.25, -0.25], resolution=0.1).modes == [-0.3]
    assert mode([2.5, 2.5], resolution=1).modes == [3.0]
    assert mode([0.15, 0.15], resolution=0.1).modes == [0.2]       # 0.15 / 0.1 = 1.4999999999999998 in float


def test_float_noise_is_cleaned():
    r = mode([0.1 + 0.2, 0.3, 0.30000000000000004], resolution=0.1)
    assert r.modes == [0.3] and r.mode_count == 3 and r.n_distinct == 1


def test_coarse_resolution_and_no_negative_zero():
    assert mode([12, 13, 17, 18], resolution=5).modes == [15.0]      # -> 10, 15, 15, 20
    r = mode([-0.02, 0.02, 0.0], resolution=0.1)
    assert r.modes == [0.0] and str(r.modes[0]) == "0.0"


@pytest.mark.parametrize("res", [None, 0, -0.1, float("nan"), float("inf")])
def test_no_usable_resolution_groups_exact_values(res):
    r = mode([0.1, 0.1, 0.11], resolution=res)
    assert r.modes == [0.1] and r.resolution_applied is False and r.n_distinct == 2


# ---- route ----

def test_route_sample_a(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A)                       # fake parameter has RESOLUTION 0.01
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d == {"n": 10, "modes": [12.0, 13.0, 14.0, 15.0], "mode_count": 2, "mode_share": 0.2, "n_distinct": 6,
                 "is_multimodal": True, "display_mode": 12.0, "tie_rule": "smallest", "ties_truncated": False, "hint": None}
    assert m["n_used"] == 10


def test_route_all_distinct_is_not_an_error(monkeypatch):
    r, _ = get(monkeypatch, [1, 2, 3])
    assert r.status_code == 200
    assert r.json()["data"] == {"n": 3, "modes": [], "mode_count": 0, "mode_share": 0.0, "n_distinct": 3,
                                "is_multimodal": False, "display_mode": None, "tie_rule": "smallest", "ties_truncated": False, "hint": None}


def test_route_null_resolution_adds_the_hint(monkeypatch):
    r, _ = get(monkeypatch, SAMPLE_A, RESOLUTION=None)
    d = r.json()["data"]
    assert d["modes"] == [12.0, 13.0, 14.0, 15.0] and d["hint"] == "continuous data, mode not meaningful"
    assert "not meaningful" in d["hint"]


def test_route_uses_the_parameter_resolution(monkeypatch):
    r, _ = get(monkeypatch, [1.04, 1.06, 1.1, 2.0], RESOLUTION=0.1)
    assert r.json()["data"]["modes"] == [1.1] and r.json()["data"]["hint"] is None


def test_route_no_readings_is_422(monkeypatch):
    r, _ = get(monkeypatch, [])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    assert (r.json()["n_found"], r.json()["n_required"]) == (0, 1)


@pytest.mark.parametrize("missing", ["machine_id", "product_id"])
def test_machine_and_product_are_required(monkeypatch, missing):
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        r = c.get(URL, params={k: v for k, v in Q.items() if k != missing})
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT" and missing in r.json()["detail"]


def test_route_errors_and_filters(monkeypatch):
    r, fake = get(monkeypatch, SAMPLE_A, {"product_id": "P9"})
    assert r.status_code == 200 and fake.last_measurement_args == (1, "M1", "P9")
    FakeRepo(monkeypatch, values=SAMPLE_A)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/mode", params=Q).status_code == 404
        assert c.get(URL, params={**Q, "from": Q["to"], "to": Q["from"]}).status_code == 400
