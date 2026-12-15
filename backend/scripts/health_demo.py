# Describe what this script does: it makes made-up machines healthy or unhealthy on the Plant health page.
"""Makes some machines HEALTHY and some UNHEALTHY on the Plant health page, with MADE-UP readings (not plant data), through the running app's own routes.

For each of four test machines it uploads 100 readings (one every 5 minutes, the last one now), creates a saved individuals chart on the first 60 readings
and fixes its limits. The two OK machines then stay steady; the two BAD machines drift upwards over their latest 25 readings (a slow drift, not a jump: a jump
would also break the range chart, and the health check then correctly says "not checked").
A machine shows Healthy only while its latest reading is under 24 hours old, so the demo goes back to "not checked" a day later.

    python scripts/health_demo.py --app http://localhost:5174 --email you@example.com --password '...'     (you need an account of the app)
Everything is saved through the app (the same uploads and routes as the pages), under that account. Run from backend/.
"""
# Import argparse to read options typed on the command line.
import argparse
# Import io (not used below, but kept in the file).
import io
# Import json to work with JSON data.
import json
# Import sys to stop the script with an exit code.
import sys
# Import the date and time tools used to build the reading times.
from datetime import datetime, timedelta, timezone

# Import httpx to send web requests to the running app.
import httpx
# Import numpy to make the made-up readings.
import numpy as np

# machine: (measurement, kind, seed). The seeds were chosen because their steady readings freeze and stay without any warning (found by trying many in memory)
# Name the four test machines, their measurement name, whether they stay steady or drift, and a seed number that makes the readings repeatable.
MACHINES = {"ORDYN_OK_1": ("OK_X", "steady", 201), "ORDYN_OK_2": ("OK_X", "steady", 203), "ORDYN_BAD_1": ("BAD_X", "drift", 204), "ORDYN_BAD_2": ("BAD_X", "drift", 205)}
# Set the number of readings per machine (100) and how many of them form the baseline (60).
N, BASELINE = 100, 60


# Define a function that makes the made-up readings for one machine.
def readings(seed: int, kind: str) -> np.ndarray:
    # Create a random number generator from the seed, so the same seed gives the same numbers.
    rng = np.random.default_rng(seed)
    # Make steady readings around 50, with the noise cut at plus or minus 2.2.
    x = 50.0 + np.clip(rng.normal(0, 1, N), -2.2, 2.2)
    # Repeat up to 40 times so that no jump in the baseline is too big for the freeze check.
    for _ in range(40):                                    # keep every jump of the baseline inside the limit of the moving range: a real freeze refuses it otherwise
        # Work out the jumps between each baseline reading and the next.
        mr = np.abs(np.diff(x[:BASELINE]))
        # Work out the average jump.
        bar = mr.mean()
        # Find the readings whose jump is more than 2.8 times the average.
        big = np.flatnonzero(mr > 2.8 * bar) + 1
        # Check whether there are no such jumps.
        if not len(big):
            # If so, stop repeating.
            break
        # Loop over the readings with a jump that is too big.
        for i in big:
            # Pull each of them closer to the reading before it.
            x[i] = x[i - 1] + np.sign(x[i] - x[i - 1]) * 2.8 * bar * 0.9
    # Check whether this machine should drift.
    if kind == "drift":                                    # +0.16 per reading over the latest 25: beyond the control limit at the end, and a run above the centre
        # If so, add a growing amount to the latest 25 readings, so they slowly rise.
        x[-25:] += 0.16 * np.arange(1, 26)
    # Return the readings.
    return x


# Define the main function that does all the work and returns an exit code.
def main() -> int:
    # Create the reader of command line options.
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Add the option for the web address of the app, with a default.
    ap.add_argument("--app", default="http://localhost:5174")
    # Add the required option for the email of the account.
    ap.add_argument("--email", required=True)
    # Add the required option for the password of the account.
    ap.add_argument("--password", required=True)
    # Read the options that the user typed.
    a = ap.parse_args()
    # Take the current time in UTC, without seconds.
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    # Round it down to the last 5 minute mark.
    last = now - timedelta(minutes=now.minute % 5)
    # Work out the start time so that the last reading is at the 5 minute mark.
    start = last - timedelta(minutes=5 * (N - 1))
    # Start the list of file rows with the header line.
    rows = ["MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID"]
    # Loop over each test machine.
    for machine, (tag, kind, seed) in MACHINES.items():
        # Make the readings for this machine.
        x = readings(seed, kind)
        # Add one file row for each reading, with its machine, tag, time, value and product.
        rows += [f"{machine},{tag},{(start + timedelta(minutes=5 * i)).strftime('%Y-%m-%d %H:%M:%S')},{v:.3f},192,P1" for i, v in enumerate(x)]
    # Open a connection to the app.
    with httpx.Client(base_url=a.app, timeout=300) as c:
        # Log in with the email and password.
        r = c.post("/api/v1/auth/login", json={"email": a.email, "password": a.password})
        # Check whether the login failed.
        if r.status_code != 200:
            # If so, print that the login was refused.
            print("login refused:", r.text)
            # Stop with an error code.
            return 1
        # Upload the rows as a CSV file.
        up = c.post("/api/v1/readings/csv", files={"file": ("health_demo.csv", "\n".join(rows).encode(), "text/csv")})
        # Check whether the upload failed.
        if up.status_code != 201:
            # If so, print that the upload was refused.
            print("upload refused:", up.text)
            # Stop with an error code.
            return 1
        # Collect the parameter id that the app gave to each machine.
        made = {p["machine_id"]: p["param_id"] for p in up.json()["data"]["parameters"]}
        # Print how many readings were uploaded and the parameters.
        print("uploaded", len(rows) - 1, "readings; parameters:", made)
        # Loop over each test machine again.
        for machine, (tag, kind, seed) in MACHINES.items():
            # Build the request that creates an individuals chart for the machine.
            body = {"param_id": made[machine], "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "machine_id": machine, "product_id": "P1",
                    # Add the baseline start and end, which are the first 60 readings.
                    "baseline_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "baseline_to": (start + timedelta(minutes=5 * (BASELINE - 1))).strftime("%Y-%m-%dT%H:%M:%SZ")}
            # Send the request to create the chart.
            ch = c.post("/api/v1/charts", json=body)
            # Check whether creating the chart failed.
            if ch.status_code != 201:
                # If so, print that the chart was refused.
                print(machine, "chart refused:", ch.text)
                # Stop with an error code.
                return 1
            # Read the id of the new chart.
            chart_id = ch.json()["data"]["chart_id"]
            # Ask the app to freeze (fix) the limits of the chart.
            fz = c.post(f"/api/v1/charts/{chart_id}/limits/freeze")
            # Print whether the limits were fixed or refused.
            print(f"{machine}: chart {chart_id}, limits {'fixed' if fz.status_code == 201 else 'REFUSED ' + fz.text[:200]}")
            # Check whether freezing failed.
            if fz.status_code != 201:
                # If so, stop with an error code.
                return 1
        # Loop over each machine to check its health.
        for machine in MACHINES:
            # Ask the app for the health of the machine.
            h = c.get(f"/api/v1/lines/{machine}/health-check").json()["data"]
            # Print the health and the reasons for each chart.
            print(f"{machine}: {h['health']}  ({'; '.join(x['reason'] for x in h['charts'])})")
    # Return 0 to say that everything worked.
    return 0


# Check whether this file is run directly, and not imported.
if __name__ == "__main__":
    # If so, run main and exit with its result.
    sys.exit(main())
