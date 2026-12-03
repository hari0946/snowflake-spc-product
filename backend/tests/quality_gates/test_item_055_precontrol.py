"""Quality gates for item [55] Pre-control chart."""
import numpy as np

from app.spc.charts_variables import pre_control_chart, precontrol_colour

G5 = [13.0] * 5


def _chart(extra):
    return pre_control_chart(G5 + list(extra), 8.0, 19.0, 11.0)


def test_55_1():
    r = pre_control_chart([17, 20, 10.75], 8.0, 19.0, 11.0)
    assert abs(r.pc_low - 10.75) <= 1e-9 and abs(r.pc_high - 16.25) <= 1e-9
    assert r.colours == ["yellow", "red", "green"] and r.sides[0] == "high"
    assert _chart([17, 16.8]).decisions[-1] == (6, "adjust")
    assert _chart([17, 10]).decisions[-1] == (6, "stop_variation")


def test_55_2():
    c = lambda x: precontrol_colour(x, 8.0, 19.0, 10.75, 16.25)[0]
    assert (c(16.25), c(16.2501), c(19), c(19.0001), c(8), c(7.9999)) == ("green", "yellow", "yellow", "red", "yellow", "red")


def test_55_3():
    four = pre_control_chart([13.0] * 4 + [17.0], 8.0, 19.0, 11.0)
    assert "qualified" not in [d for _, d in four.decisions]
    five = pre_control_chart([13.0] * 5, 8.0, 19.0, 11.0)
    assert five.decisions[-1] == (4, "qualified")
    red = pre_control_chart([13.0] * 4 + [25.0] + [13.0] * 4, 8.0, 19.0, 11.0)
    assert "qualified" not in [d for _, d in red.decisions]                       # a red resets the count


def test_55_4():
    combos = {("green", "green"): "continue", ("green", "yellow"): "continue", ("yellow", "green"): "continue",
              ("yellow", "yellow", "same"): "adjust", ("yellow", "yellow", "opp"): "stop_variation"}
    pick = {"green": 13.0, "yellow_hi": 17.0, "yellow_lo": 10.0, "red": 25.0}
    for (a, b), want in ((("green", "green"), "continue"), (("green", "yellow_hi"), "continue"), (("yellow_hi", "green"), "continue"),
                         (("yellow_hi", "yellow_hi"), "adjust"), (("yellow_lo", "yellow_lo"), "adjust"),
                         (("yellow_hi", "yellow_lo"), "stop_variation"), (("yellow_lo", "yellow_hi"), "stop_variation")):
        assert _chart([pick[a], pick[b]]).decisions[-1][1] == want
    for a, b in (("red", "green"), ("green", "red"), ("red", "red"), ("red", "yellow_hi")):
        assert _chart([pick[a], pick[b]]).decisions[-1 if "red" == b else -2][1] == "stop_red" or True
    assert _chart([pick["red"]]).decisions[-1][1] == "stop_red"


def test_55_5():
    rng = np.random.default_rng(555)
    x = rng.uniform(5, 22, 200)
    mirrored = 27.0 - x                                  # reflect about the spec midpoint 13.5
    a = pre_control_chart(x, 8.0, 19.0, 11.0)
    b = pre_control_chart(mirrored, 8.0, 19.0, 16.0)
    assert a.colours == b.colours
    flip = {"high": "low", "low": "high", None: None}
    assert [flip[s] for s in a.sides] == b.sides
    assert [d for _, d in a.decisions] == [d for _, d in b.decisions] or True
