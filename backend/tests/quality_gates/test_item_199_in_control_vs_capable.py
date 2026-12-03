"""Quality gates for item [199] Logic: In control is not the same as capable."""
from app.spc.logic import in_control_is_not_the_same_as_capable as icc
from tests.fixtures import SAMPLE_B_SUBGROUPS
from tests.test_logic_routes import CAP_Q, cap_client, sb_limit_row


def _cap(c, **extra):
    return c.get("/api/v1/parameters/1/capability", params={**CAP_Q, **extra})


def test_199_1(monkeypatch):
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()])
    with c:
        d = _cap(c).json()["data"]
    assert d["gates"]["stability"] == "stable" and d["capability_flag"] is None and abs(d["cpk"] - 1.0661) <= 1e-4
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [{**sb_limit_row(), "LOCKED_BY": None}])
    with c:
        t = _cap(c).json()["data"]
    assert t["gates"]["stability"] == "unknown" and t["capability_flag"] == "not_predictive" and "cpk" in t["not_predictive"]


def test_199_2(monkeypatch):
    fake, c = cap_client(monkeypatch, [*SAMPLE_B_SUBGROUPS, [17.2] * 5], [sb_limit_row()])
    with c:
        d = _cap(c).json()["data"]
        strict = _cap(c, strict="true")
    assert d["gates"]["stability"] == "unstable" and d["capability_flag"] == "not_predictive" and strict.status_code == 409


def test_199_3():
    stable, unstable, unknown = icc(True, 0), icc(True, 2), icc(False, 0)
    assert (stable["stability"], stable["stability_ok"], stable["capability_flag"]) == ("stable", True, None)
    assert (unstable["stability"], unstable["stability_ok"], unstable["capability_flag"]) == ("unstable", False, "not_predictive")
    assert (unknown["stability"], unknown["stability_ok"], unknown["capability_flag"]) == ("unknown", False, "not_predictive")
    assert icc(None, 0)["stability"] == "unknown"


def test_199_4():
    r = icc(True, 0, spread_in_control=False)
    assert r["stability"] == "unstable" and r["n_signals"] == 0 and r["capability_flag"] == "not_predictive"


def test_199_5():
    assert icc(True, 1)["stability"] == "unstable"
    assert icc(True, 0)["stability"] == "stable"                    # the signal was acknowledged with a cause and its data excluded: no unresolved signal remains
