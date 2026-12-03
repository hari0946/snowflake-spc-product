"""Quality gates for item [208] Logic: How much data for capability."""
import math

import numpy as np
from scipy import stats

from app.spc import capability as cap
from app.spc.logic import capability_verdict, how_much_data_for_capability as hm
from tests.fixtures import SAMPLE_B_SUBGROUPS
from tests.test_logic_routes import CAP_Q, cap_client, sb_limit_row


def test_208_1(monkeypatch):
    ci = cap.capability_confidence_intervals(1.2, "cpk", 30, 29)
    assert abs((ci["upper"] - ci["lower"]) / 2 - 0.3311) <= 1e-4 and abs(ci["lower"] - 0.8689) <= 1e-4 and abs(ci["upper"] - 1.5311) <= 1e-4
    assert capability_verdict(1.2, ci["lower"]) == "not_demonstrated"
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()], min_n=30)             # N 20 in production
    with c:
        r = c.get("/api/v1/parameters/1/capability", params=CAP_Q)
    assert r.status_code == 422 and (r.json()["n_found"], r.json()["n_required"]) == (20, 30)
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()], min_n=20)             # minimum overridden for testing
    with c:
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
    assert abs(d["cpk"] - 1.0661) <= 1e-4
    ten = cap_client(monkeypatch, [[12, 15, 11, 14, 13], [16, 12, 14, 15, 13]], [sb_limit_row()], min_n=30)[1]
    with ten:
        assert ten.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["n_required"] == 30


def test_208_2():
    assert hm(100, None)["n_preferred"] is True and hm(99, None)["n_preferred"] is False and hm(60, 25)["n_preferred"] is True and hm(60, 24)["n_preferred"] is False
    assert hm(30, None)["n_ok"] is True and hm(29, None)["n_ok"] is False


def test_208_3():
    cp_ci = cap.capability_confidence_intervals(1.2, "cp", 30, 29)
    assert abs(cp_ci["lower"] - 1.2 * math.sqrt(stats.chi2.ppf(0.025, 29) / 29)) <= 1e-12 and abs(cp_ci["upper"] - 1.2 * math.sqrt(stats.chi2.ppf(0.975, 29) / 29)) <= 1e-12
    k = cap.capability_confidence_intervals(1.2, "cpk", 30, 29)
    half = stats.norm.ppf(0.975) * math.sqrt(1 / (9 * 30) + 1.2 ** 2 / (2 * 29))
    assert abs(k["lower"] - (1.2 - half)) <= 1e-12 and abs(k["upper"] - (1.2 + half)) <= 1e-12


def test_208_4():
    assert capability_verdict(1.40, 1.10) == "not_demonstrated" and capability_verdict(1.40, 1.40) == "demonstrated" and capability_verdict(1.40, 1.10, rule="point") == "demonstrated"


def test_208_5(monkeypatch):
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()])
    with c:
        cov = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]["coverage"]
    assert cov["n_subgroups"] == 4 and cov["n_shifts"] >= 1 and cov["from"] is not None and cov["to"] is not None and cov["from"] <= cov["to"] and "n_lots" in cov
