"""Quality gates for item [206] Logic: Sampling frequency."""
import numpy as np
from scipy import stats

from app.spc.logic import fraction_nonconforming_after_shift as fnc, sampling_frequency as sf
from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import client

URL = "/api/v1/calculators/sampling-frequency"


def test_206_1(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    body = {"design": {"n": 4, "rules": ["WE1"]}, "shift_sigma": 1.5, "interval_s": 3600, "rate_per_h": 600}
    with c:
        d = c.post(URL, json=body).json()["data"]
        half = c.post(URL, json={**body, "interval_s": 1800}).json()["data"]
    assert abs(d["arl1"] - 2.0) <= 1e-2 and abs(stats.norm.sf(3 - 1.5 * 2) + stats.norm.cdf(-3 - 3) - 0.5) <= 1e-3
    assert abs(d["hours_to_detect"] - 1.5) <= 1e-2 and abs(d["hours_to_detect_without_correction"] - 2.0) <= 1e-2 and abs(d["units_before_detection"] - 900) <= 6
    assert abs(d["arl0"] - 370.4) <= 0.1 and abs(d["hours_between_false_alarms"] - 370.4) <= 0.1
    assert abs(half["hours_to_detect"] - d["hours_to_detect"] / 2) <= 1e-6 and abs(half["false_alarms_per_day"] - 2 * d["false_alarms_per_day"]) <= 1e-6


def test_206_2():
    for delta in (1.0, 1.5, 2.0):
        ref = stats.norm.cdf((8 - 13.5 - delta * 1.7197) / 1.7197) + 1 - stats.norm.cdf((19 - 13.5 - delta * 1.7197) / 1.7197)
        assert abs(fnc(8, 19, 13.5, 1.7197, delta) - ref) <= 1e-12


def test_206_3(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        d = c.post(URL, json={"design": {"n": 1}, "interval_s": 3600}).json()["data"]
    assert [r["shift_sigma"] for r in d["by_shift"]] == [1.0, 1.5, 2.0] and all(r["arl1"] > 0 for r in d["by_shift"])


def test_206_4():
    p0, p1 = fnc(8, 19, 13.5, 1.7197, 0.0), fnc(8, 19, 13.5, 1.7197, 1.5)
    r = sf(370.4, 2.0, 3600, rate_per_h=600, fraction_nonconforming=p1)
    assert abs(r["expected_nonconforming_units"] - 1.5 * 600 * p1) <= 1e-9 and r["units_before_detection"] == 900.0
    half = sf(370.4, 2.0, 1800, rate_per_h=600, fraction_nonconforming=p1)
    assert abs(half["expected_nonconforming_units"] * 2 - r["expected_nonconforming_units"]) <= 1e-9 and p1 > p0


def test_206_5():
    minutes, hours = sf(370.4, 2.0, 30 * 60), sf(370.4, 2.0, 0.5 * 3600)
    assert minutes == hours and abs(minutes["hours_to_detect"] - 0.75) <= 1e-12 and abs(sf(370.4, 2.0, 900)["hours_to_detect"] - 0.375) <= 1e-12
