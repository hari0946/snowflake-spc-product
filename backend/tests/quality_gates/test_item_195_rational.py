"""Quality gates for item [195] Logic: Rational subgrouping."""
import numpy as np

from app.spc.logic import rational_subgrouping as rs
from app.spc.subgroups import grand_mean_and_average_spread as gm

T5 = [0, 10, 20, 30, 40]


def _g(keys, times=T5, **kw):
    return {"keys": keys, "times": times, **kw}


def test_195_1():
    r = rs({1: _g({"machine": [7, 7, 7, 8, 7]})})
    assert r["mixed"] == [{"subgroup_id": 1, "reasons": ["machine"]}]
    ok = rs({1: _g({"machine": [7] * 5, "product": ["a"] * 5, "shift": ["A"] * 5})}, max_span_s=100)
    assert ok["n_mixed"] == 0
    sh = rs({1: _g({"machine": [7] * 5, "product": ["a"] * 5, "shift": ["A", "A", "A", "B", "B"]})})
    assert sh["mixed"][0]["reasons"] == ["shift"]


def test_195_2():
    keys = {"machine": [7] * 5}
    nominal = 30
    assert rs({1: _g(keys, [0, 15, 30, 45, 60])}, max_span_s=2 * nominal)["n_mixed"] == 0             # exactly 2 x nominal: valid
    r = rs({1: _g(keys, [0, 15, 30, 45, 61])}, max_span_s=2 * nominal)
    assert r["mixed"][0]["reasons"] == ["span"]


def test_195_3():
    r = rs({1: _g({"machine": [7, 8]}, [0, 1]), 2: _g({"machine": [7]}, [0])})
    assert r["n_subgroups"] == 1                                                                         # a one-reading subgroup is not audited


def test_195_4():
    groups = [np.array(g, float) for g in ([12, 15, 11, 14, 13], [16, 12, 14, 15, 13], [11, 13, 12, 14, 10], [15, 14, 16, 13, 17], [30, 10, 12, 33, 9])]
    audit = rs({i: _g({"machine": [7, 7, 7, 8, 7] if i == 4 else [7] * 5}) for i in range(5)})
    mixed_ids = {m["subgroup_id"] for m in audit["mixed"]}
    kept = [g for i, g in enumerate(groups) if i not in mixed_ids]
    all5, four = gm(groups), gm(kept)
    assert mixed_ids == {4} and len(kept) == 4 and abs(four.rbar - 4.0) <= 1e-12 and abs(all5.rbar - np.mean([np.ptp(g) for g in groups])) <= 1e-12 and four.rbar != all5.rbar


def test_195_5():
    r = rs({1: _g({"machine": [7, 8, 7, 8, 7]}, multi_cavity=True), 2: _g({"machine": [7, 8, 7, 8, 7]})})
    assert r["routed"] == [{"subgroup_id": 1, "route_to": "THREE_WAY"}] and [m["subgroup_id"] for m in r["mixed"]] == [2]
