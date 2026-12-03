"""Quality gates for item [161] Average time to signal."""
from app.spc.run_length import average_time_to_signal as ats

H = 3600.0


def test_161_1():
    a = ats(370, H)
    assert a["ats_seconds"] == 370 * H and a["ats_human"] == "15.4 days" and abs(370 / 24 - 15.4167) <= 1e-3
    b = ats(2, H, rate_per_hour=600)
    assert b["ats_seconds"] == 2 * H and b["ats_mid_interval_seconds"] == 1.5 * H and b["units_at_risk"] == 1200.0


def test_161_2():
    for arl in (2.0, 10.0, 370.0):
        assert ats(arl, H)["ats_mid_interval_seconds"] == (arl - 0.5) * H


def test_161_3():
    assert ats(10, 60.0)["ats_seconds"] == 600.0 and ats(10, 0.5 * 3600)["ats_seconds"] == ats(10, 30 * 60)["ats_seconds"] == 18000.0 and ats(10, 30.0)["ats_seconds"] == 300.0


def test_161_4():
    r = ats(3, 1800.0, rate_per_hour=400, fraction_nonconforming=0.02)
    assert abs(r["units_at_risk"] - (3 * 1800 / 3600 * 400)) <= 1e-9 and abs(r["nonconforming_at_risk"] - r["units_at_risk"] * 0.02) <= 1e-9


def test_161_5():
    r = ats(10, H, operating_fraction=2 / 3)                    # planned downtime is a third of the clock
    assert r["ats_seconds"] == 10 * H and abs(r["ats_clock_seconds"] - 10 * H * 1.5) <= 1e-9
    assert r["ats_seconds"] < r["ats_clock_seconds"]            # excluding planned downtime gives the shorter figure
