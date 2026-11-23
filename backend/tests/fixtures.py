"""Shared test samples. A TEST line that names Sample A, B, C or E uses these exactly.
Any other sample is written out in the prompt that uses it, not here."""
import numpy as np

# Sample A (n = 10)
SAMPLE_A = np.array([12, 15, 11, 14, 13, 16, 12, 14, 15, 13], dtype="float64")

# Sample B: 4 subgroups of 5, 20 readings in this order
SAMPLE_B_SUBGROUPS = (
    (12, 15, 11, 14, 13),
    (16, 12, 14, 15, 13),
    (11, 13, 12, 14, 10),
    (15, 14, 16, 13, 17),
)
SAMPLE_B = np.array([v for sg in SAMPLE_B_SUBGROUPS for v in sg], dtype="float64")
SAMPLE_B_2D = np.array(SAMPLE_B_SUBGROUPS, dtype="float64")  # shape (4, 5)

# Sample C (n = 10)
SAMPLE_C = np.array([5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3], dtype="float64")

# Sample E (n = 9)
SAMPLE_E = np.array([10, 11, 11, 12, 12, 12, 13, 15, 20], dtype="float64")
