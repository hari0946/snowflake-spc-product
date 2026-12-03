"""Quality gates for item [207] Logic: How much data for limits."""
from app.spc.logic import how_much_data_for_limits as hm
from tests.fixtures import SAMPLE_B_SUBGROUPS
from tests.test_logic_routes import QE, guarded, sb_frame, xbar_chart


def test_207_1(monkeypatch):
    assert hm(4, 20)["limit_status"] == "trial" and hm(22, 110)["limit_status"] == "provisional"
    assert hm(25, 125)["limit_status"] == "established" and hm(25, 75)["limit_status"] == "provisional"
    fake, c = guarded(monkeypatch, [1], chart=xbar_chart(), frame=sb_frame(SAMPLE_B_SUBGROUPS))
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
    assert r.status_code == 409 and (r.json()["n_found"], r.json()["n_required"]) == (4, 20)


def test_207_2():
    assert hm(19, 95)["limit_status"] == "trial" and hm(20, 100)["limit_status"] == "provisional"
    assert hm(24, 120)["limit_status"] == "provisional" and hm(25, 120)["limit_status"] == "established"
    assert hm(25, 99)["limit_status"] == "provisional" and hm(25, 100)["limit_status"] == "established"


def test_207_3():
    assert hm(19, 19)["limit_status"] == "trial" and hm(20, 20)["limit_status"] == "provisional" and hm(100, 100)["limit_status"] == "established"


def test_207_4():
    assert hm(22, 110)["limit_status"] == "provisional" and hm(22 - 3, 110 - 15)["limit_status"] == "trial"            # exclusions leave 19 subgroups
    assert hm(22 - 3, 95)["may_freeze"] is False


def test_207_5():
    r = hm(12, 12, n_products=4)
    assert r["limit_status"] == "trial" and r["route_to"] == "ZMR"
    assert hm(12, 12)["route_to"] is None and hm(30, 150, n_products=4)["route_to"] is None
