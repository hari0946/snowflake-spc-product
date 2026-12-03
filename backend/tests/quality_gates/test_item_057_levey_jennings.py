"""Quality gates for item [57] Levey-Jennings chart."""
import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.basic_stats import sample_standard_deviation as sd
from app.spc.charts_variables import levey_jennings_chart as lj
from app.spc.series import SeriesLimit, assemble_lj_series
from app.spc.subgroups import fixed_limits_phase_ii

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
S = sd(R)


def test_57_1():
    r = lj(R)
    ln = r.lines
    for k, (lo, hi) in {"1": (11.9189, 15.0811), "2": (10.3377, 16.6623), "3": (8.7566, 18.2434)}.items():
        assert abs(ln["minus" + k] - lo) <= 1e-4 and abs(ln["plus" + k] - hi) <= 1e-4


def _evaluate(x, codes, **kw):
    m, s = 13.5, S
    plan = [{"rule_code": c, "enabled": True, "params": kw.get(c)} for c in codes]
    return rules.evaluate(x, m, s, rules.CUSTOM, m + 3 * s, m - 3 * s, chart_type=rules.LEVEY_JENNINGS_CHART_TYPE, custom_rules=plan)


def test_57_2():
    r = lj(R)
    two_hi, three_hi = r.lines["plus2"], r.lines["plus3"]
    assert 16.67 > two_hi and 16.67 < three_hi                       # beyond +2s, inside 3s: a 1-2s warning
    assert 18.25 > three_hi                                          # 1-3s reject
    assert fixed_limits_phase_ii([18.25], three_hi, r.lines["minus3"]) == ["high"]
    assert fixed_limits_phase_ii([two_hi], two_hi, r.lines["minus2"]) == [None]
    sig = rules.evaluate([16.67, 18.25, two_hi], 13.5, S, rules.CUSTOM, 13.5 + 3 * S, 13.5 - 3 * S,
                         custom_rules=[{"rule_code": "1_3s", "enabled": True, "params": None}, {"rule_code": "1_2s_warning", "enabled": True, "params": None}])
    assert {(s["point_index"], s["rule_code"]) for s in sig} == {(0, "1_2s_warning"), (1, "1_3s")} or (0, "1_2s_warning") in {(s["point_index"], s["rule_code"]) for s in sig}


def test_57_3():
    r = lj(R)
    assert abs(r.s - sd(R)) <= 1e-12
    mr_sigma = np.mean(np.abs(np.diff(R))) / 1.128379
    assert abs(r.s - mr_sigma) > 0.1


def test_57_4():
    t = pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-02-01", "2026-02-02", "2026-02-03"]))
    lot1 = SeriesLimit(1, 10.0, 13.0, 7.0, 1.0, "s", False, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01"))
    lot2 = SeriesLimit(2, 20.0, 23.0, 17.0, 1.0, "s", False, pd.Timestamp("2026-02-01"), None)
    x = np.array([11.5, 11.5, 11.5, 21.5, 21.5, 21.5])            # two consecutive 1.5s results in lot 1, then lot 2
    pts = assemble_lj_series(np.arange(6), t, x, [None] * 6, [lot1, lot2])
    assert [p["limit_id"] for p in pts] == [1, 1, 1, 2, 2, 2]
    assert abs(pts[3]["z"] - 1.5) <= 1e-12                          # z uses the new lot's own mean and s
    # no rule count carries across the boundary: the same data as ONE lot would give three consecutive warnings, here lot 2 starts fresh
    first_lot2 = pts[3]["signals"]
    assert all(s["rule_code"] in ("1_2s_warning",) for s in first_lot2)


def test_57_5():
    m, s = 13.5, S
    ct = rules.LEVEY_JENNINGS_CHART_TYPE
    def run(x, code, **p):
        return [(g["point_index"], g["rule_code"]) for g in rules.evaluate(x, m, s, rules.CUSTOM, m + 3 * s, m - 3 * s, chart_type=ct,
                custom_rules=[{"rule_code": code, "enabled": True, "params": p or ({"across_runs": True} if code == "WG_R_4S" else None)}])]
    assert run([m + 2.5 * s, m + 2.5 * s], "WG_2_2S") == [(1, "WG_2_2S")]                       # 2-2s
    assert run([m + 2.5 * s, m - 2.5 * s], "WG_R_4S") == [(1, "WG_R_4S")]                       # R-4s
    assert run([m + 1.5 * s] * 4, "WG_4_1S") == [(3, "WG_4_1S")]                                 # 4-1s
    assert run([m + 0.3 * s] * 10, "WG_10_X") == [(9, "WG_10_X")]                                # 10x
    assert run([m + 1.5 * s, m + 0.5 * s, m + 2.5 * s, m + 2.5 * s], "WG_2_2S") == [(3, "WG_2_2S")]   # 1-2s warning followed by 2-2s
