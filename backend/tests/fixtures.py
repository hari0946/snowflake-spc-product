# Explain that this file holds the shared test samples A, B, C and E.
"""Shared test samples. A TEST line that names Sample A, B, C or E uses these exactly.
Any other sample is written out in the prompt that uses it, not here."""
# Import numpy to build number arrays.
import numpy as np

# Sample A (n = 10)
# Store sample A, ten readings, as an array of decimal numbers.
SAMPLE_A = np.array([12, 15, 11, 14, 13, 16, 12, 14, 15, 13], dtype="float64")

# Sample B: 4 subgroups of 5, 20 readings in this order
# Start the tuple of sample B, which has four groups of five readings.
SAMPLE_B_SUBGROUPS = (
    # Write the first group of five readings.
    (12, 15, 11, 14, 13),
    # Write the second group of five readings.
    (16, 12, 14, 15, 13),
    # Write the third group of five readings.
    (11, 13, 12, 14, 10),
    # Write the fourth group of five readings.
    (15, 14, 16, 13, 17),
)
# Flatten all groups into one array of 20 readings in order.
SAMPLE_B = np.array([v for sg in SAMPLE_B_SUBGROUPS for v in sg], dtype="float64")
# Keep the same readings as a table with 4 rows and 5 columns.
SAMPLE_B_2D = np.array(SAMPLE_B_SUBGROUPS, dtype="float64")  # shape (4, 5)

# Sample C (n = 10)
# Store sample C, ten readings, as an array of decimal numbers.
SAMPLE_C = np.array([5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3], dtype="float64")

# Sample E (n = 9)
# Store sample E, nine readings, as an array of decimal numbers.
SAMPLE_E = np.array([10, 11, 11, 12, 12, 12, 13, 15, 20], dtype="float64")
