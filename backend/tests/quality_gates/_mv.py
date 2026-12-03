"""Helper: sample data whose sample mean and covariance are exactly the given moments."""
import numpy as np


def data_with_moments(m, mean, cov, seed=0):
    rng = np.random.default_rng(seed)
    p = len(mean)
    z = rng.standard_normal((m, p))
    z -= z.mean(axis=0)
    l0 = np.linalg.cholesky(np.cov(z, rowvar=False))
    z = z @ np.linalg.inv(l0).T                       # sample covariance = identity
    return np.asarray(mean, float) + z @ np.linalg.cholesky(np.asarray(cov, float)).T


S2 = np.array([[2.5, 1.124], [1.124, 0.796]])
MU2 = np.array([13.5, 6.59])
