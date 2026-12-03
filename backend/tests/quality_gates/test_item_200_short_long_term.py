"""Quality gates for item [200] Logic: Short-term and long-term variation."""
import numpy as np
import pytest

from app.spc.capability import expected_parts_per_million as eppm
from app.spc.logic import KindedSigma, cp_index_requires_within, pp_index_requires_overall, short_term_and_long_term_variation as stlt
from app.spc.subgroups import sigma_estimates
from tests.fixtures import SAMPLE_B_SUBGROUPS
from tests.test_logic_routes import CAP_Q, cap_client, sb_limit_row


def _d(monkeypatch):
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()])
    with c:
        return c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]


def test_200_1(monkeypatch):
    d = _d(monkeypatch)
    assert abs(d["sigma_within"] - 1.7197) <= 1e-4 and abs(d["sigma_overall"] - 1.8496) <= 1e-4 and abs(d["cpk"] - 1.0661) <= 1e-4 and abs(d["ppk"] - 0.9912) <= 1e-4
    assert abs(d["overall_over_within"] - 1.0755) <= 1e-4 and abs(d["ppk_over_cpk"] - 0.9298) <= 1e-4


def test_200_2():
    within, overall = KindedSigma(1.7197, "within"), KindedSigma(1.8496, "overall")
    with pytest.raises(ValueError):
        cp_index_requires_within(overall, 8, 19)
    with pytest.raises(ValueError):
        pp_index_requires_overall(within, 8, 19)
    assert abs(cp_index_requires_within(within, 8, 19) - 1.0661) <= 1e-4 and abs(pp_index_requires_overall(overall, 8, 19) - 0.9912) <= 1e-4


def test_200_3(monkeypatch):
    d = _d(monkeypatch)
    assert d["cpm_sigma_kind"] == "overall"                                            # Cpm default
    assert abs(d["p_total_overall"] * 1e6 - eppm(d["mean"], d["sigma_overall"], 8.0, 19.0)["ppm_total"]) <= 1e-3       # expected PPM as delivered
    lo, hi = d["natural_process_limits"]["lower"], d["natural_process_limits"]["upper"]
    assert abs(lo - (d["mean"] - 3 * d["sigma_within"])) <= 1e-9 and abs(hi - (d["mean"] + 3 * d["sigma_within"])) <= 1e-9   # control limits use within


def test_200_4():
    w = KindedSigma(1.0, "within")
    assert stlt(w, KindedSigma(1.31, "overall"))["between_subgroup_movement"] is True
    assert stlt(w, KindedSigma(1.31, "overall"))["message"] == "process moves between subgroups"
    assert stlt(w, KindedSigma(1.29, "overall"))["between_subgroup_movement"] is False and stlt(w, KindedSigma(1.29, "overall"))["message"] is None


def test_200_5():
    drift = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
    assert sigma_estimates(drift).overall_over_within > 2.0
    stable = np.random.default_rng(2005).normal(10, 1, 300)
    assert abs(sigma_estimates(stable).overall_over_within - 1.0) < 0.15
