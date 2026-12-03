"""Quality gates for item [202] Logic: Normality assumption."""
import numpy as np

from app.spc.logic import NORMALITY_NEXT_STEPS, normality_assumption as na
from tests.fixtures import SAMPLE_B_SUBGROUPS
from tests.quality_gates._cap import ALL20
from tests.test_logic_routes import CAP_Q, cap_client, sb_limit_row

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]


def test_202_1():
    r = na(ALL20)
    assert abs(r["statistic"] - 0.2533) <= 1e-3 and abs(r["p_value"] - 0.697) <= 1e-3 and r["normality_ok"] is True and r["test"] == "anderson_darling"
    s = na(R2)
    assert s["normality_ok"] is None and s["status"] == "not_assessed" and s["test"] == "shapiro_wilk" and abs(s["p_value"] - 0.015) <= 5e-3
    assert "FEWER_THAN_20_READINGS_NORMALITY_NOT_ASSESSED" in s["warnings"]


def test_202_2():
    rng = np.random.default_rng(2022)
    assert na(rng.normal(0, 1, 19))["test"] == "shapiro_wilk" and na(rng.normal(0, 1, 20))["test"] == "anderson_darling"


def test_202_3(monkeypatch):
    fake, c = cap_client(monkeypatch, [*SAMPLE_B_SUBGROUPS, [17.2] * 5], [sb_limit_row()])
    with c:
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
    assert d["gates"]["stability"] == "unstable" and d["gates"]["normality_ok"] is None
    assert d["normality"]["status"] == "not_assessed" and d["normality"]["reason"] == "PROCESS_NOT_STABLE"


def test_202_4():
    r = na(np.random.default_rng(2024).lognormal(0, 1, 200))
    assert r["normality_ok"] is False and r["next_steps"] == NORMALITY_NEXT_STEPS
    assert NORMALITY_NEXT_STEPS[:4] == ["look for outliers", "look for mixtures of populations", "check for a physical bound", "check rounding / measurement resolution"]
    assert NORMALITY_NEXT_STEPS[-1].startswith("then a fitted distribution")


def test_202_5():
    assert na(np.random.default_rng(2025).lognormal(0, 1, 200))["normality_ok"] is False
