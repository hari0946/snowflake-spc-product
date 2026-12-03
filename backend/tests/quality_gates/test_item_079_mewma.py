"""Quality gates for item [79] MEWMA."""
import numpy as np
import pytest

from app.errors import PreconditionFailed
from app.spc.multivariate import MEWMA_H, mewma

SIG = np.array([[1.0, 0.5], [0.5, 1.0]])


def test_79_1():
    r = mewma(np.array([[1.0, 0.8], [1.2, 0.9]]), [0.0, 0.0], SIG, 0.2, 200)
    assert np.allclose(r.z[0], [0.2, 0.16], atol=1e-9) and abs(0.2 / 1.8 * (1 - 0.8 ** 2) - 0.04) <= 1e-9
    assert abs(r.t2[0] - 1.12) <= 1e-3
    z2 = 0.2 * np.array([1.2, 0.9]) + 0.8 * np.array([0.2, 0.16])
    assert np.allclose(r.z[1], z2) and np.allclose(z2, [0.4, 0.308])
    c2 = 0.2 / 1.8 * (1 - 0.8 ** 4)
    assert abs(c2 - 0.0656) <= 1e-4 and abs(r.t2[1] - float(z2 @ np.linalg.solve(c2 * SIG, z2))) <= 1e-9


def test_79_2():
    x = np.random.default_rng(792).multivariate_normal([0, 0], SIG, 50)
    r = mewma(x, [0.0, 0.0], SIG, 1.0, 200, H=100.0)
    ref = np.einsum("ij,jk,ik->i", x, np.linalg.inv(SIG), x)
    assert np.allclose(r.t2, ref, atol=1e-9)


def test_79_3():
    rng = np.random.default_rng(793)
    shift = np.array([0.7, 0.7])
    from scipy import stats
    cut = stats.chi2.ppf(0.995, 2)
    e_mewma, e_t2 = [], []
    for _ in range(150):
        x = rng.multivariate_normal(shift, SIG, 400)
        a = np.flatnonzero(mewma(x, [0.0, 0.0], SIG, 0.2, 200).signal)
        t = np.flatnonzero(np.einsum("ij,jk,ik->i", x, np.linalg.inv(SIG), x) > cut)
        e_mewma.append(a[0] if len(a) else 400); e_t2.append(t[0] if len(t) else 400)
    assert np.mean(e_mewma) < np.mean(e_t2)


def test_79_4():
    assert MEWMA_H[(2, 0.2, 200)] == 9.65
    r = mewma(np.zeros((3, 2)) + 0.1, [0.0, 0.0], SIG, 0.2, 200)
    assert r.H == 9.65 and r.h_source != ""
    with pytest.raises(PreconditionFailed):
        mewma(np.zeros((3, 2)), [0.0, 0.0], SIG, 0.3, 200)             # no design value for this combination -> 409


def test_79_5():
    x = np.array([[3.0, 3.0], [3.0, 3.0], [0.1, 0.1], [0.1, 0.1]])
    r = mewma(x, [0.0, 0.0], SIG, 0.2, 200, restarts=[2])
    assert np.allclose(r.z[2], 0.2 * x[2])                                  # Z restarted from 0
