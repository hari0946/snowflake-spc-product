"""Quality gates for item [141] Chi-square test of independence."""
import numpy as np
from scipy import stats

from app.spc.inference import chi_square_test_of_independence as ci

T = [[20, 10], [15, 35]]


def test_141_1():
    r = ci(T)
    assert [c["expected"] for c in r["cells"]] == [13.125, 16.875, 21.875, 28.125] and r["n"] == 80
    exp = np.array([c["expected"] for c in r["cells"]])
    obs = np.array([20, 10, 15, 35], float)
    assert abs(r["chi2"] - np.sum((obs - exp) ** 2 / exp)) <= 1e-9 and r["df"] == 1 and abs(r["chi2"] - 10.2434) <= 1e-3


def test_141_2():
    ref = stats.chi2_contingency(np.array(T), correction=False)
    r = ci(T)
    assert abs(r["chi2"] - ref.statistic) <= 1e-12 and r["df"] == ref.dof and abs(r["p_value"] - ref.pvalue) <= 1e-12
    assert np.allclose([c["expected"] for c in r["cells"]], ref.expected_freq.ravel())


def test_141_3():
    rng = np.random.default_rng(1413)
    for _ in range(100):
        t = rng.integers(5, 60, (3, 4))
        r = ci(t)
        e = np.array([c["expected"] for c in r["cells"]]).reshape(3, 4)
        assert abs(e.sum() - t.sum()) <= 1e-9 and np.allclose(e.sum(0), t.sum(0)) and np.allclose(e.sum(1), t.sum(1))


def test_141_4():
    small = [[3, 1], [1, 4]]
    r = ci(small)
    assert r["method"] == "fisher" and abs(r["p_value"] - stats.fisher_exact(small).pvalue) <= 1e-12


def test_141_5():
    rng = np.random.default_rng(1415)
    for _ in range(50):
        t = rng.integers(3, 50, (3, 5))
        a, b = ci(t), ci(t.T)
        assert abs(a["chi2"] - b["chi2"]) <= 1e-9 and a["df"] == b["df"] and abs(a["p_value"] - b["p_value"]) <= 1e-12
