"""Quality gates for item [170] OEE."""
import numpy as np

from app.spc.supporting import oee


def _row(planned, run, total, good, ideal=1.0):
    return {"planned_min": planned, "run_min": run, "total_count": total, "good_count": good, "ideal_cycle_min": ideal}


def test_170_1():
    t = oee([_row(480, 432, 410, 400)])["totals"]
    assert abs(t["availability"] - 0.9) <= 1e-4 and abs(t["performance"] - 0.9491) <= 1e-4 and abs(t["quality"] - 0.9756) <= 1e-4
    assert abs(t["oee"] - 0.8333) <= 1e-4 and abs(t["oee"] - 400 * 1 / 480) <= 1e-12


def test_170_2():
    rng = np.random.default_rng(1702)
    for _ in range(300):
        planned = float(rng.uniform(100, 600))
        run = float(rng.uniform(0.3, 1.0) * planned)
        ideal = float(rng.uniform(0.2, 2.0))
        total = int(rng.integers(1, int(run / ideal) + 1))               # performance never above 1 here, so no cap is involved
        good = int(rng.integers(0, total + 1))
        t = oee([_row(planned, run, total, good, ideal)])["totals"]
        assert abs(t["oee"] - good * ideal / planned) <= 1e-9


def test_170_3():
    a, b = _row(480, 432, 410, 400), _row(120, 60, 50, 30)
    r = oee([a, b])
    summed = (432 + 60) / (480 + 120) * min(1.0, (410 + 50) / (432 + 60)) * (430 / 460)
    avg = (r["rows"][0]["oee"] + r["rows"][1]["oee"]) / 2
    assert abs(r["totals"]["oee"] - summed) <= 1e-12 and abs(r["totals"]["oee"] - avg) > 1e-3
    assert r["totals"]["planned_min"] == 600 and r["totals"]["good_count"] == 430


def test_170_4():
    rows = [_row(480, 432, 410, 400, 1.0), _row(300, 250, 200, 190, 1.2)]
    r = oee(rows)
    productive = sum(x["ideal_cycle_min"] * x["good_count"] for x in rows)
    assert abs(sum(r["losses"].values()) - (780 - productive)) <= 1e-9


def test_170_5():
    r = oee([_row(100, 50, 80, 80, 1.0)])                             # ideal x total = 80 min in 50 min of running: performance 1.6
    t = r["totals"]
    assert t["performance"] == 1.0 and t["performance_capped"] is True and abs(t["performance_uncapped"] - 1.6) <= 1e-12
    assert abs(t["oee"] - 0.5 * 1.0 * 1.0) <= 1e-12
