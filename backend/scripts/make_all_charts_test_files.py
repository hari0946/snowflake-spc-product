"""Writes the TWO made-up test files that, uploaded on Upload CSV, make every chart of the Charts page draw (made-up numbers, NOT plant data):

    test_data/TEST_ONLY_measurements_all_charts.csv   kind "Measurements"
    test_data/TEST_ONLY_defects_all_charts.csv        kind "Defect records"

Both use the machine ORDYN_ALL and the measurement ALL_X (the defect file's inspections, events and defect classes belong to ALL_X, so one selection on Charts has
readings AND defect records). Run from backend/:   python scripts/make_all_charts_test_files.py
"""
import io
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "test_data"
MACHINE, X, Y = "ORDYN_ALL", "ALL_X", "ALL_Y"
START = datetime(2026, 3, 1, 0, 0, 0)
HOURS = 600                                    # readings per product and measurement: one an hour, 25 days
rng = np.random.default_rng(20260203)


def noise(n, sd=1.0, clip=2.4):
    """Roughly normal, cut at +-2.4 sd: a good baseline has no point beyond its limits."""
    return np.clip(rng.normal(0.0, sd, n), -clip * sd, clip * sd)


def calm(x, n=300, factor=2.8):
    """Keep the moving range of the first n points inside its own limit (a few big jumps would make a real freeze refuse the baseline)."""
    for _ in range(30):
        mr = np.abs(np.diff(x[:n]))
        bar = mr.mean()
        too_big = np.flatnonzero(mr > factor * bar) + 1
        if not len(too_big):
            break
        for i in too_big:
            x[i] = x[i - 1] + np.sign(x[i] - x[i - 1]) * factor * bar * 0.9
    return x


def write(name, rows):
    (OUT / name).write_text("\r\n".join(rows) + "\r\n", encoding="utf-8", newline="")
    print(f"{OUT / name}: {len(rows) - 1} rows")


# ------------------------------------------------------------------ the measurement file
rows = ["MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID,LOT_ID,LSL,USL,TARGET"]
for k, product in enumerate(("P1", "P2", "P3")):
    t0 = START + timedelta(hours=HOURS * k)
    x = 50.0 + 0.6 * k + noise(HOURS)
    if k == 0:
        x = 50.0 + calm(x - 50.0)
    if k == 0:                                  # a few isolated spikes late in the first product: signals for the fixed-limit chart (not a shift, so no trend)
        for i, v in ((420, 4.6), (480, -4.4), (555, 4.9)):
            x[i] = 50.0 + v
    y = 40.0 + 0.8 * (x - 50.0) + noise(HOURS, 0.5)
    for i in range(HOURS):
        ts = (t0 + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
        lot = f"LOT-{product}-{'A' if i < HOURS // 2 else 'B'}"               # a control lot per product and half
        rows.append(f"{MACHINE},{X},{ts},{x[i]:.3f},192,{product},{lot},45,55,50")
        rows.append(f"{MACHINE},{Y},{ts},{y[i]:.3f},192,{product},{lot},35,45,40")
write("TEST_ONLY_measurements_all_charts.csv", rows)

# ------------------------------------------------------------------ the defect file (everything inside the window of product P1)
HEAD = "RECORD_TYPE,MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS,OPPORTUNITIES,EVENT_TYPE,STARTED_AT,ENDED_AT,NOTE,DEFECT_CLASS,DEFECT_COUNT,WEIGHT"
rows = [HEAD]
CLASSES = (("SCRATCH", 1, 1.6), ("DENT", 3, 0.7), ("CRACK", 10, 0.25))        # name, weight (made up), mean count per inspection
counts = []
for i in range(40):                                                          # an inspection of 50 items every 15 hours
    ts = (START + timedelta(hours=15 * i)).strftime("%Y-%m-%d %H:%M:%S")
    per = [int(rng.poisson(mean)) for _, _, mean in CLASSES]
    defects = sum(per)
    defectives = defects if defects <= 3 else (defects + 1) // 2           # fewer bad items than defects when an item has several
    rows.append(f"INSPECTION,{MACHINE},{X},{ts},50,{defectives},{defects},5,,,,,,,")
    counts.append((ts, per))
t = START + timedelta(hours=30)
for i in range(14):                                                          # 14 breakdowns, one to three days apart (the G chart counts whole days)
    end = t + timedelta(minutes=int(rng.integers(5, 25)))
    rows.append(f"EVENT,{MACHINE},,,,,,,BREAKDOWN,{t.strftime('%Y-%m-%d %H:%M:%S')},{end.strftime('%Y-%m-%d %H:%M:%S')},made-up test event {i + 1},,,")
    t += timedelta(hours=int(rng.integers(20, 75)))
for ts, per in counts:
    for (name, weight, _), n in zip(CLASSES, per):
        rows.append(f"DEFECT,{MACHINE},{X},{ts},,,,,,,,,{name},{n},{weight}")
write("TEST_ONLY_defects_all_charts.csv", rows)
