"""Quality gates for item [166] Variables sampling plan."""
import numpy as np
import pytest

from app.spc import supporting
from app.spc.supporting import variables_sampling_plan as vp

R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_166_1():
    r = vp(R10, 1.5, usl=19)
    assert abs(r["mean"] - 13.5) <= 1e-9 and abs(r["s"] - 1.5811) <= 1e-4 and r["n"] == 10
    assert abs(r["q_upper"] - 3.4786) <= 1e-4 and r["decision"] == "accept"
    both = vp(R10, 1.5, lsl=8, usl=19)
    assert abs(both["q_lower"] - 3.4786) <= 1e-4 and both["decision"] == "accept"
    shifted = vp([v + 3.5 for v in R10], 1.5, usl=19)
    assert abs(shifted["mean"] - 17.0) <= 1e-9 and abs(shifted["q_upper"] - 1.2649) <= 1e-4 and shifted["decision"] == "reject"


def test_166_2():
    s = float(np.std(R10, ddof=1))
    k = (19 - 13.5) / s
    assert vp(R10, k, usl=19)["decision"] == "accept"                      # Q exactly equal to k -> accept
    assert vp(R10, k + 1e-9, usl=19)["decision"] == "reject"


def test_166_3():
    # the ISO 3951 / Z1.9 values have not arrived: only the table's loading and structure are tested
    assert isinstance(supporting.load_variables_plan_table(), __import__("collections.abc", fromlist=["Mapping"]).Mapping)
    supporting.validate_variables_plan_table({"1.0": {"K": {"n": 10, "k": 1.5}, "L": {"n": 15, "k": 1.6}}})
    for bad in ({"1.0": {"K": {"n": 1, "k": 1.5}}}, {"1.0": {"K": {"n": 10}}}, {"1.0": {"K": {"n": 10, "k": 0}}}, {"1.0": "K"}, [1]):
        with pytest.raises(ValueError):
            supporting.validate_variables_plan_table(bad)


def test_166_4():
    ok_upper_bad_lower = vp(R10, 1.5, lsl=12.0, usl=19)                     # lower Q = (13.5 - 12) / 1.58 = 0.95 < 1.5
    assert ok_upper_bad_lower["q_upper"] >= 1.5 and ok_upper_bad_lower["q_lower"] < 1.5 and ok_upper_bad_lower["decision"] == "reject"
    bad_upper = vp(R10, 1.5, lsl=8, usl=15.0)
    assert bad_upper["q_lower"] >= 1.5 and bad_upper["q_upper"] < 1.5 and bad_upper["decision"] == "reject"


def test_166_5():
    a = vp(R10, 1.5, lsl=8, usl=20)
    mid = (8 + 20) / 2
    mirrored = vp([2 * mid - v for v in R10], 1.5, lsl=8, usl=20)
    assert abs(mirrored["q_upper"] - a["q_lower"]) <= 1e-12 and abs(mirrored["q_lower"] - a["q_upper"]) <= 1e-12
