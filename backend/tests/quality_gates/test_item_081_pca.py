"""Quality gates for item [81] PCA charts (T2 and SPE)."""
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA

from app.spc.multivariate import hotelling_t2_individual_readings as t2i, pca_charts_t2_and_spe as pca
from tests.quality_gates._mv import MU2, S2, data_with_moments

BASE = data_with_moments(10, MU2, S2)
NEW = np.array([[16.0, 5.0]])


def test_81_1():
    model, sc = pca(BASE, NEW, scaling="covariance", a=1)
    assert abs(model.eigenvalues[0] - 3.0584) <= 1e-3 and abs(model.eigenvalues[1] - 0.2376) <= 1e-3
    assert np.allclose(model.loadings[:, 0], [0.8956, 0.4449], atol=1e-3)
    assert abs(sc["scores"][0, 0] - 1.5315) <= 1e-3 and abs(sc["t2"][0] - 0.7669) <= 1e-3
    d = NEW[0] - MU2
    resid = d - (d @ model.loadings[:, 0]) * model.loadings[:, 0]
    assert abs(sc["spe"][0] - float(resid @ resid)) <= 1e-9


def test_81_2():
    model, _ = pca(BASE, None, scaling="covariance", a=2)
    vals, vecs = np.linalg.eigh(S2)
    assert np.allclose(sorted(model.eigenvalues), sorted(vals), atol=1e-9)
    sk = PCA(n_components=2).fit(BASE)
    assert np.allclose(model.eigenvalues, sk.explained_variance_, atol=1e-9)
    assert np.allclose(np.abs(model.loadings.T), np.abs(sk.components_), atol=1e-9)


def test_81_3():
    model, sc = pca(BASE, NEW, scaling="covariance", a=2)
    assert abs(sc["t2"][0] - 27.8425) <= 1e-3 and abs(sc["t2"][0] - t2i(BASE, NEW).t2_new[0]) <= 1e-9
    assert abs(sc["spe"][0]) <= 1e-9 and model.spe_ucl is None


def test_81_4():
    model, _ = pca(BASE, None, scaling="covariance", a=1)
    vals = model.eigenvalues
    th1, th2 = vals[1:].sum(), (vals[1:] ** 2).sum()
    assert abs(model.spe_ucl - th2 / th1 * stats.chi2.ppf(1 - 0.0027, th1 ** 2 / th2)) <= 1e-9


def test_81_5():
    a, _ = pca(BASE, None, scaling="covariance", a=1)
    b, _ = pca(BASE, None, scaling="covariance", a=1)
    assert np.array_equal(a.loadings, b.loadings) and a.loadings[np.argmax(np.abs(a.loadings[:, 0])), 0] > 0
