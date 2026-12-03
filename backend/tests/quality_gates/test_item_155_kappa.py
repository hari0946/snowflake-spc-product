"""Quality gates for item [155] Attribute agreement (kappa)."""
import numpy as np
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import cohens_kappa

from app.spc.msa import cohen_kappa


def _study():
    # 400 items stand in for the gate's 100 (62.5 % cannot be a whole number of 100 items): 340 agree, A good 280 (70 %), B good 250 (62.5 %)
    a = [1] * 235 + [1] * 45 + [0] * 15 + [0] * 105
    b = [1] * 235 + [0] * 45 + [1] * 15 + [0] * 105
    return a, b


def test_155_1():
    a, b = _study()
    r = cohen_kappa(a, b)
    assert abs(r["p_o"] - 0.85) <= 1e-12 and abs(np.mean(a) - 0.70) <= 1e-12 and abs(np.mean(b) - 0.625) <= 1e-12
    assert abs(r["p_e"] - 0.5500) <= 1e-4 and abs(r["kappa"] - 0.6667) <= 1e-4
    assert abs(r["se"] - np.sqrt(0.85 * 0.15 / (400 * 0.45 ** 2))) <= 1e-12


def test_155_2():
    a, b = _study()
    r = cohen_kappa(a, b)
    assert abs(r["kappa"] - cohen_kappa_score(a, b)) <= 1e-12
    table = np.array([[235, 45], [15, 105]])
    assert abs(r["kappa"] - cohens_kappa(table).kappa) <= 1e-9


def test_155_3():
    x = [1, 0, 1, 1, 0, 0, 1, 0]
    assert abs(cohen_kappa(x, x)["kappa"] - 1.0) <= 1e-12
    rng = np.random.default_rng(1553)
    a, b = rng.integers(0, 2, 5000), rng.integers(0, 2, 5000)
    assert abs(cohen_kappa(a, b)["kappa"]) < 0.05
    assert cohen_kappa(x, [1 - v for v in x])["kappa"] < 0


def test_155_4():
    a, b = _study()
    assert abs(cohen_kappa(a, b)["kappa"] - cohen_kappa(b, a)["kappa"]) <= 1e-12


def test_155_5():
    a, b = [1] * 95 + [0] * 5, [1] * 95 + [1] * 5
    r = cohen_kappa(a, b)
    assert abs(r["p_o"] - 0.95) <= 1e-12 and r["kappa"] is not None and r["kappa"] < r["p_o"]            # raw agreement beside kappa, unbalanced categories
