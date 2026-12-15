# Describe what this script does: it writes two made-up test files.
"""Writes the TWO made-up test files that, uploaded on Upload CSV, make every chart of the Charts page draw (made-up numbers, NOT plant data):

    test_data/TEST_ONLY_measurements_all_charts.csv   kind "Measurements"
    test_data/TEST_ONLY_defects_all_charts.csv        kind "Defect records"

Both use the machine ORDYN_ALL and the measurement ALL_X (the defect file's inspections, events and defect classes belong to ALL_X, so one selection on Charts has
readings AND defect records). Run from backend/:   python scripts/make_all_charts_test_files.py
"""
# Import io (not used below, but kept in the file).
import io
# Import the date and time tools used to build the reading times.
from datetime import datetime, timedelta
# Import Path to work with file paths.
from pathlib import Path

# Import numpy to make the made-up numbers.
import numpy as np

# Set the folder where the test files are written.
OUT = Path(__file__).resolve().parents[2] / "test_data"
# Name the test machine and the two measurements.
MACHINE, X, Y = "ORDYN_ALL", "ALL_X", "ALL_Y"
# Set the time of the first reading.
START = datetime(2026, 3, 1, 0, 0, 0)
# Set the number of readings per product and measurement: one an hour for 25 days.
HOURS = 600                                    # readings per product and measurement: one an hour, 25 days
# Create a random number generator with a fixed seed, so the numbers are always the same.
rng = np.random.default_rng(20260203)


# Define a function that makes random noise.
def noise(n, sd=1.0, clip=2.4):
    # Explain that the noise is roughly normal and cut at plus or minus 2.4 standard deviations.
    """Roughly normal, cut at +-2.4 sd: a good baseline has no point beyond its limits."""
    # Return random numbers that are cut at the limit.
    return np.clip(rng.normal(0.0, sd, n), -clip * sd, clip * sd)


# Define a function that calms down large jumps in the first readings.
def calm(x, n=300, factor=2.8):
    # Explain why this is needed.
    """Keep the moving range of the first n points inside its own limit (a few big jumps would make a real freeze refuse the baseline)."""
    # Repeat up to 30 times.
    for _ in range(30):
        # Work out the jumps between each reading and the next.
        mr = np.abs(np.diff(x[:n]))
        # Work out the average jump.
        bar = mr.mean()
        # Find the jumps that are too big.
        too_big = np.flatnonzero(mr > factor * bar) + 1
        # Check whether there are none.
        if not len(too_big):
            # If so, stop repeating.
            break
        # Loop over the readings with a jump that is too big.
        for i in too_big:
            # Pull each of them closer to the reading before it.
            x[i] = x[i - 1] + np.sign(x[i] - x[i - 1]) * factor * bar * 0.9
    # Return the calmed readings.
    return x


# Define a function that writes a file.
def write(name, rows):
    # Write the rows to the file, with Windows line endings.
    (OUT / name).write_text("\r\n".join(rows) + "\r\n", encoding="utf-8", newline="")
    # Print the file name and how many rows were written.
    print(f"{OUT / name}: {len(rows) - 1} rows")


# ------------------------------------------------------------------ the measurement file
# Start the list of rows with the header line of the measurement file.
rows = ["MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID,LOT_ID,LSL,USL,TARGET"]
# Loop over the three products.
for k, product in enumerate(("P1", "P2", "P3")):
    # Work out when this product starts.
    t0 = START + timedelta(hours=HOURS * k)
    # Make the readings of the first measurement for this product.
    x = 50.0 + 0.6 * k + noise(HOURS)
    # Check whether this is the first product.
    if k == 0:
        # If so, calm down the jumps in its baseline.
        x = 50.0 + calm(x - 50.0)
    # Check whether this is the first product.
    if k == 0:                                  # a few isolated spikes late in the first product: signals for the fixed-limit chart (not a shift, so no trend)
        # If so, loop over a few chosen positions and spike sizes.
        for i, v in ((420, 4.6), (480, -4.4), (555, 4.9)):
            # Add a spike to the reading at each position.
            x[i] = 50.0 + v
    # Make the second measurement from the first, with its own noise.
    y = 40.0 + 0.8 * (x - 50.0) + noise(HOURS, 0.5)
    # Loop over each hour.
    for i in range(HOURS):
        # Work out the time of the reading as text.
        ts = (t0 + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
        # Pick a lot name for this product and half of the run.
        lot = f"LOT-{product}-{'A' if i < HOURS // 2 else 'B'}"               # a control lot per product and half
        # Add a row for the first measurement.
        rows.append(f"{MACHINE},{X},{ts},{x[i]:.3f},192,{product},{lot},45,55,50")
        # Add a row for the second measurement.
        rows.append(f"{MACHINE},{Y},{ts},{y[i]:.3f},192,{product},{lot},35,45,40")
# Write the measurement file.
write("TEST_ONLY_measurements_all_charts.csv", rows)

# ------------------------------------------------------------------ the defect file (everything inside the window of product P1)
# Set the header line of the defect file.
HEAD = "RECORD_TYPE,MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS,OPPORTUNITIES,EVENT_TYPE,STARTED_AT,ENDED_AT,NOTE,DEFECT_CLASS,DEFECT_COUNT,WEIGHT"
# Start the list of rows with that header line.
rows = [HEAD]
# Define the defect classes with their weights and average counts.
CLASSES = (("SCRATCH", 1, 1.6), ("DENT", 3, 0.7), ("CRACK", 10, 0.25))        # name, weight (made up), mean count per inspection
# Start an empty list to remember the counts of each inspection.
counts = []
# Loop over 40 inspections.
for i in range(40):                                                          # an inspection of 50 items every 15 hours
    # Work out the time of the inspection as text.
    ts = (START + timedelta(hours=15 * i)).strftime("%Y-%m-%d %H:%M:%S")
    # Make a random count for each defect class.
    per = [int(rng.poisson(mean)) for _, _, mean in CLASSES]
    # Add the counts up to get the total defects.
    defects = sum(per)
    # Work out how many items were defective, which is fewer than the defects when an item has several.
    defectives = defects if defects <= 3 else (defects + 1) // 2           # fewer bad items than defects when an item has several
    # Add a row for the inspection.
    rows.append(f"INSPECTION,{MACHINE},{X},{ts},50,{defectives},{defects},5,,,,,,,")
    # Remember the counts of this inspection.
    counts.append((ts, per))
# Set the time of the first breakdown.
t = START + timedelta(hours=30)
# Loop over 14 breakdowns.
for i in range(14):                                                          # 14 breakdowns, one to three days apart (the G chart counts whole days)
    # Work out when the breakdown ended.
    end = t + timedelta(minutes=int(rng.integers(5, 25)))
    # Add a row for the breakdown.
    rows.append(f"EVENT,{MACHINE},,,,,,,BREAKDOWN,{t.strftime('%Y-%m-%d %H:%M:%S')},{end.strftime('%Y-%m-%d %H:%M:%S')},made-up test event {i + 1},,,")
    # Move on to the time of the next breakdown.
    t += timedelta(hours=int(rng.integers(20, 75)))
# Loop over the remembered counts of each inspection.
for ts, per in counts:
    # Loop over each class with its count.
    for (name, weight, _), n in zip(CLASSES, per):
        # Add a row for the count of that class.
        rows.append(f"DEFECT,{MACHINE},{X},{ts},,,,,,,,,{name},{n},{weight}")
# Write the defect file.
write("TEST_ONLY_defects_all_charts.csv", rows)
