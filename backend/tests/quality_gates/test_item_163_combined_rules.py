"""Quality gates for item [163] Combined false-alarm rate of several rules."""
import itertools

from app.spc.run_length import combined_false_alarm_rate_of_several_rules as comb, simulate_arl

WE = ["WE1", "WE2", "WE3", "WE4"]


def test_163_1():
    assert abs(comb(["WE1"])["arl"] - 370.4) <= 0.05
    r = comb(WE)
    assert abs(r["arl"] - 91.75) <= 0.01 and abs(r["vs_rule1_only"] - 4.04) <= 0.01 and abs(r["false_alarms_per_1000_points"] - 10.9) <= 0.05
    assert abs(1000 / 370.4 - 2.7) <= 0.01
    s = simulate_arl(WE, n_runs=200000, seed=12345)
    assert abs(s["arl"] - 91.75) <= 1.0


def test_163_2():
    exact = comb(["WE1", "WE2"])["arl"]
    sim = simulate_arl(["WE1", "WE2"], n_runs=100000, seed=12345)["arl"]
    assert abs(sim - exact) / exact < 0.02


def test_163_3():
    single = [comb([r])["arl"] for r in WE]
    naive = 1 / sum(1 / a for a in single)                      # summing the individual risks
    assert abs(comb(WE)["arl"] - naive) > 5.0


def test_163_4():
    base = {c: comb(list(c))["arl"] for n in (1, 2, 3, 4) for c in itertools.combinations(WE, n)}
    for c, v in base.items():
        for extra in WE:
            if extra not in c:
                assert comb(list(c) + [extra])["arl"] <= v + 1e-9


def test_163_5():
    a, b = simulate_arl(["WE1", "WE2"], n_runs=20000, seed=7), simulate_arl(["WE1", "WE2"], n_runs=20000, seed=7)
    assert a == b
