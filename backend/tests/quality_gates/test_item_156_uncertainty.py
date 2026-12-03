"""Quality gates for item [156] Measurement uncertainty."""
import math

import numpy as np
from scipy import stats

from app.spc.msa import measurement_uncertainty as mu


def _b(v, **kw):
    return {"source": kw.pop("source", "s"), "type": "B", "value": v, "distribution": kw.pop("distribution", "standard"), **kw}


def test_156_1():
    r = mu([_b(0.03), _b(0.02), _b(0.04)])
    assert abs(r["u_combined"] - 0.0539) <= 1e-4 and abs(r["u_expanded"] - 0.1077) <= 1e-4 and r["k"] == 2.0
    assert [round(s["contribution_pct"], 1) for s in r["sources"]] == [31.0, 13.8, 55.2]


def test_156_2():
    a = 0.6
    assert abs(mu([_b(a, distribution="rectangular")])["sources"][0]["standard_uncertainty"] - a / math.sqrt(3)) <= 1e-12 and abs(a / math.sqrt(3) - 0.5774 * a) <= 1e-4
    assert abs(mu([_b(a, distribution="triangular")])["sources"][0]["standard_uncertainty"] - a / math.sqrt(6)) <= 1e-12
    assert abs(mu([_b(a, distribution="normal", k=2.0)])["sources"][0]["standard_uncertainty"] - a / 2.0) <= 1e-12


def test_156_3():
    base = mu([_b(0.03), _b(0.02), _b(0.04)])
    dbl = mu([_b(0.03), _b(0.02), _b(0.04, sensitivity=2.0)])
    cu = lambda c: c * 0.04
    assert abs(dbl["u_combined"] ** 2 - (0.03 ** 2 + 0.02 ** 2 + cu(2.0) ** 2)) <= 1e-12 and abs(cu(2.0) - 2 * cu(1.0)) <= 1e-15      # that component doubles
    assert dbl["sources"][2]["contribution_pct"] > base["sources"][2]["contribution_pct"]


def test_156_4():
    rng = np.random.default_rng(1564)
    for _ in range(100):
        src = [_b(float(rng.uniform(0.01, 0.1)), sensitivity=float(rng.uniform(0.5, 3))) for _ in range(int(rng.integers(2, 7)))]
        assert abs(sum(s["contribution_pct"] for s in mu(src)["sources"]) - 100) <= 1e-9


def test_156_5():
    a = {"source": "rep", "type": "A", "value": 0.05, "n": 5}
    b = _b(0.02, df=10)
    r = mu([a, b])
    cu = [0.05 / math.sqrt(5), 0.02]
    uc = math.sqrt(sum(v ** 2 for v in cu))
    nu = uc ** 4 / (cu[0] ** 4 / 4 + cu[1] ** 4 / 10)
    assert abs(r["nu_eff"] - nu) <= 1e-9 and nu < 30 and abs(r["k"] - stats.t.ppf(0.975, nu)) <= 1e-12 and r["k"] > 2.0
