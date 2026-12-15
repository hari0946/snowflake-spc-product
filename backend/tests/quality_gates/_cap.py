# Import numpy to work with arrays of numbers.
import numpy as np

# Store four subgroups of five readings each.
SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
# Join all subgroups into one list of 20 readings.
ALL20 = [v for g in SG for v in g]
# Store a list of ten readings.
R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
# Set the lower and upper specification limits.
LSL, USL = 8.0, 19.0
# Store the within-subgroup sigma, which is R-bar divided by the d2 constant.
SW = 4.0 / 2.3259289                       # R-bar / d2(5) = 1.7197
