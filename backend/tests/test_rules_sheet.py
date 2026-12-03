"""Rules sheet (19 rules): each function named by the sheet exists, is the registered rule of its code, and reproduces the sheet's truth tables."""
import numpy as np
import pytest

from app.spc import rules as R

NAMES = {"rule_1_one_point_beyond_3_sigma": "R1_BEYOND_3S", "rule_2_2_of_3_beyond_2_sigma": "R2_2OF3_2S", "rule_3_4_of_5_beyond_1_sigma": "R3_4OF5_1S",
         "rule_4_8_in_a_row_on_one_side": "R4_RUN_8", "rule_5_9_in_a_row_on_one_side": "R5_RUN_9", "rule_6_6_in_a_row_rising_or_falling": "R6_TREND_6",
         "rule_7_14_in_a_row_alternating": "R7_ALTERNATING_14", "rule_8_15_in_a_row_within_1_sigma": "R8_STRATIFICATION_15",
         "rule_9_8_in_a_row_beyond_1_sigma_none_within": "R9_MIXTURE_8", "rule_7_in_a_row_on_one_side": "AIAG_RUN_7",
         "rule_7_in_a_row_rising_or_falling": "AIAG_TREND_7", "rule_1_3s": "WG_1_3S", "rule_2_2s": "WG_2_2S", "rule_r_4s": "WG_R_4S", "rule_4_1s": "WG_4_1S",
         "rule_10_x": "WG_10_X", "cusum_signal": "CUSUM_SIGNAL", "ewma_signal": "EWMA_SIGNAL"}


def test_every_sheet_function_exists_and_is_the_registered_rule():
    for fn, code in NAMES.items():
        assert getattr(R, fn) is R.RULES[code], fn
    assert callable(R.runs_about_the_median) and "RUNS_MEDIAN" in R.RULES


def sig(fn, values, cl=0.0, sigma=1.0, **kw):
    ctx = R.build_context(values, cl, sigma, kw.get("ucl"), kw.get("lcl"), kw.get("comparison", "strict"))
    return [(s["point_index"], s["side"]) for s in getattr(R, fn)(ctx, kw.get("params"))]


def test_rule_1_rounding_and_clamping():
    assert sig("rule_1_one_point_beyond_3_sigma", [3.13]) == [(0, "UPPER")]
    assert sig("rule_1_one_point_beyond_3_sigma", [3.0000000000000004]) == []            # float noise is not a signal
    assert sig("rule_1_one_point_beyond_3_sigma", [3.0], comparison="inclusive") == [(0, "UPPER")]
    assert sig("rule_1_one_point_beyond_3_sigma", [-3.01]) == [(0, "LOWER")]
    assert sig("rule_1_one_point_beyond_3_sigma", [0.0], cl=2.326, sigma=0.8, ucl=[4.9], lcl=[0.0]) == []      # R chart n = 5, clamped LCL
    assert sig("rule_1_3s", [107], cl=100, sigma=2, ucl=106, lcl=94) == [(0, "UPPER")] and sig("rule_1_3s", [106.0], cl=100, sigma=2, ucl=106, lcl=94) == []


def test_sheet_truth_tables():
    assert sig("rule_2_2_of_3_beyond_2_sigma", [2.3, 0.4, 2.6]) == [(2, "UPPER")] and sig("rule_2_2_of_3_beyond_2_sigma", [2.3, 0.4, -2.6]) == []
    assert sig("rule_3_4_of_5_beyond_1_sigma", [1.2, 1.5, 0.3, 1.1, 1.8]) == [(4, "UPPER")]
    assert sig("rule_4_8_in_a_row_on_one_side", [14, 15, 14, 16, 15, 14, 17, 14], cl=13.5) == [(7, "UPPER")]
    assert sig("rule_5_9_in_a_row_on_one_side", [13, 12, 13, 11, 12, 13, 12, 13, 12], cl=13.5) == [(8, "LOWER")]
    assert sig("rule_6_6_in_a_row_rising_or_falling", [12.1, 12.8, 13.4, 14.0, 14.9, 15.6]) == [(5, "UPPER")]
    assert sig("rule_7_14_in_a_row_alternating", [1, 2] * 7) == [(13, None)]
    assert sig("rule_8_15_in_a_row_within_1_sigma", [0.2, -0.5, 0.9, -0.3, 0.1, 0.4, -0.8, 0.6, -0.2, 0.3, 0.0, -0.6, 0.7, -0.1, 0.5]) == [(14, None)]
    assert sig("rule_9_8_in_a_row_beyond_1_sigma_none_within", [1.4, -1.6, 1.2, -1.3, 1.5, -1.1, 1.7, -1.4]) == [(7, None)]
    assert sig("rule_7_in_a_row_on_one_side", [14, 15, 14, 16, 15, 14, 17], cl=13.5) == [(6, "UPPER")]
    assert sig("rule_7_in_a_row_rising_or_falling", [12.1, 12.6, 13.0, 13.5, 14.2, 14.8, 15.5]) == [(6, "UPPER")]
    kw = dict(cl=100, sigma=2, ucl=106, lcl=94)
    assert sig("rule_2_2s", [104.5, 104.8], **kw) == [(1, "UPPER")] and sig("rule_r_4s", [105, 95], params={"across_runs": True}, **kw) == [(1, None)]
    assert sig("rule_4_1s", [103, 102.5, 103.4, 102.2], **kw) == [(3, "UPPER")]
    assert sig("rule_10_x", [100.4, 101.2, 100.1, 102.0, 100.9, 100.3, 101.5, 100.2, 100.8, 101.1], cl=100) == [(9, "UPPER")]


def test_chart_level_and_time_weighted():
    A = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
    assert R.runs_about_the_median(A)["runs"] == 9
    assert R.cusum_signal_cusum_chart([12, 15, 15.9, 16.25, 16.05], 13, 1.5, 0.5, 5.0)["signal"][-1] == "UPPER"
    assert R.ewma_signal_ewma_chart([13, 13, 13, 13, (14.6 - 0.8 * 13) / 0.2], 13, 1.5, 0.2, 3.0)["signal"][-1] == "UPPER"
