"""Makes some machines HEALTHY and some UNHEALTHY on the Plant health page, with MADE-UP readings (not plant data), through the running app's own routes.

For each of four test machines it uploads 100 readings (one every 5 minutes, the last one now), creates a saved individuals chart on the first 60 readings
and fixes its limits. The two OK machines then stay steady; the two BAD machines drift upwards over their latest 25 readings (a slow drift, not a jump: a jump
would also break the range chart, and the health check then correctly says "not checked").
A machine shows Healthy only while its latest reading is under 24 hours old, so the demo goes back to "not checked" a day later.

    python scripts/health_demo.py --app http://localhost:5174 --email you@example.com --password '...'     (you need an account of the app)
Everything is saved through the app (the same uploads and routes as the pages), under that account. Run from backend/.
"""
import argparse
import io
import json
import sys
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np

# machine: (measurement, kind, seed). The seeds were chosen because their steady readings freeze and stay without any warning (found by trying many in memory)
MACHINES = {"ORDYN_OK_1": ("OK_X", "steady", 201), "ORDYN_OK_2": ("OK_X", "steady", 203), "ORDYN_BAD_1": ("BAD_X", "drift", 204), "ORDYN_BAD_2": ("BAD_X", "drift", 205)}
N, BASELINE = 100, 60


def readings(seed: int, kind: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = 50.0 + np.clip(rng.normal(0, 1, N), -2.2, 2.2)
    for _ in range(40):                                    # keep every jump of the baseline inside the limit of the moving range: a real freeze refuses it otherwise
        mr = np.abs(np.diff(x[:BASELINE]))
        bar = mr.mean()
        big = np.flatnonzero(mr > 2.8 * bar) + 1
        if not len(big):
            break
        for i in big:
            x[i] = x[i - 1] + np.sign(x[i] - x[i - 1]) * 2.8 * bar * 0.9
    if kind == "drift":                                    # +0.16 per reading over the latest 25: beyond the control limit at the end, and a run above the centre
        x[-25:] += 0.16 * np.arange(1, 26)
    return x


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default="http://localhost:5174")
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    a = ap.parse_args()
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0, tzinfo=None)
    last = now - timedelta(minutes=now.minute % 5)
    start = last - timedelta(minutes=5 * (N - 1))
    rows = ["MACHINE_ID,TAG,TS,VALUE,QUALITY,PRODUCT_ID"]
    for machine, (tag, kind, seed) in MACHINES.items():
        x = readings(seed, kind)
        rows += [f"{machine},{tag},{(start + timedelta(minutes=5 * i)).strftime('%Y-%m-%d %H:%M:%S')},{v:.3f},192,P1" for i, v in enumerate(x)]
    with httpx.Client(base_url=a.app, timeout=300) as c:
        r = c.post("/api/v1/auth/login", json={"email": a.email, "password": a.password})
        if r.status_code != 200:
            print("login refused:", r.text)
            return 1
        up = c.post("/api/v1/readings/csv", files={"file": ("health_demo.csv", "\n".join(rows).encode(), "text/csv")})
        if up.status_code != 201:
            print("upload refused:", up.text)
            return 1
        made = {p["machine_id"]: p["param_id"] for p in up.json()["data"]["parameters"]}
        print("uploaded", len(rows) - 1, "readings; parameters:", made)
        for machine, (tag, kind, seed) in MACHINES.items():
            body = {"param_id": made[machine], "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "machine_id": machine, "product_id": "P1",
                    "baseline_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "baseline_to": (start + timedelta(minutes=5 * (BASELINE - 1))).strftime("%Y-%m-%dT%H:%M:%SZ")}
            ch = c.post("/api/v1/charts", json=body)
            if ch.status_code != 201:
                print(machine, "chart refused:", ch.text)
                return 1
            chart_id = ch.json()["data"]["chart_id"]
            fz = c.post(f"/api/v1/charts/{chart_id}/limits/freeze")
            print(f"{machine}: chart {chart_id}, limits {'fixed' if fz.status_code == 201 else 'REFUSED ' + fz.text[:200]}")
            if fz.status_code != 201:
                return 1
        for machine in MACHINES:
            h = c.get(f"/api/v1/lines/{machine}/health-check").json()["data"]
            print(f"{machine}: {h['health']}  ({'; '.join(x['reason'] for x in h['charts'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
