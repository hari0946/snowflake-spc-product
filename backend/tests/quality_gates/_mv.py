# Explain that this helper builds sample data with exactly the given mean and covariance.
"""Helper: sample data whose sample mean and covariance are exactly the given moments."""
# Import numpy to work with arrays of numbers.
import numpy as np


# Define the function that builds the data from the wanted moments and a seed.
def data_with_moments(m, mean, cov, seed=0):
    # Create a random number generator with the given seed so results repeat.
    rng = np.random.default_rng(seed)
    # Count the number of variables from the length of the mean.
    p = len(mean)
    # Make random numbers with m rows and p columns.
    z = rng.standard_normal((m, p))
    # Subtract each column's average so the sample mean becomes zero.
    z -= z.mean(axis=0)
    # Find the Cholesky factor of the current covariance.
    l0 = np.linalg.cholesky(np.cov(z, rowvar=False))
    # Rescale the data so its sample covariance becomes the identity.
    z = z @ np.linalg.inv(l0).T                       # sample covariance = identity
    # Return the data shaped to the wanted mean and covariance.
    return np.asarray(mean, float) + z @ np.linalg.cholesky(np.asarray(cov, float)).T


# Store the example covariance matrix for two variables.
S2 = np.array([[2.5, 1.124], [1.124, 0.796]])
# Store the example mean values for two variables.
MU2 = np.array([13.5, 6.59])
