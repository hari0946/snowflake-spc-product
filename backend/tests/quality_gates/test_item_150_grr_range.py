"""Quality gates for item [150] Gauge R&R (average and range method)."""
import numpy as np

from app.spc import msa
from app.spc.subgroups import d3_and_d4

CUBE = np.array([[[10.1, 10.2], [10.3, 10.2]], [[12.0, 12.1], [12.2, 12.1]], [[14.1, 14.0], [14.2, 14.3]]])


def test_150_1():
    x = msa.gauge_r_r_average_and_range_method(CUBE)
    assert abs(x["r_bar"] - 0.1) <= 1e-3 and x["k1"] == 0.8862 and abs(x["ev"] - 0.0886) <= 1e-3
    om = CUBE.mean(axis=(0, 2))
    assert abs(om[0] - 12.0833) <= 1e-3 and abs(om[1] - 12.2167) <= 1e-3 and abs(x["xbar_diff"] - 0.1333) <= 1e-3 and x["k2"] == 0.7071
    assert abs(x["av"] - 0.0871) <= 1e-3 and abs(x["grr"] - 0.1242) <= 1e-3


def test_150_2():
    assert msa.K1[2] == 0.8862 and msa.K1[3] == 0.5908 and msa.K2[2] == 0.7071 and msa.K2[3] == 0.5231
    assert msa.K3[3] == 0.5231 and msa.K3[2] == 0.7071


def test_150_3():
    a = msa.gauge_r_r_anova_method(CUBE, pool_p=1.0)
    x = msa.gauge_r_r_average_and_range_method(CUBE)
    gap = abs(a["grr"] - x["grr"]) / a["grr"]
    print("GRR gap, average-and-range vs ANOVA:", round(100 * gap, 2), "%")
    assert gap < 0.15                                               # documented gap: 0.1242 vs 0.1155 is about 7.5 %


def test_150_4():
    spiky = CUBE.copy()
    spiky[0, 0, 0] = 9.0
    x = msa.gauge_r_r_average_and_range_method(spiky)
    d4 = d3_and_d4(2)[1]
    assert x["provisional"] is True and any(c["range"] > d4 * x["r_bar"] for c in x["range_out_of_control"])


def test_150_5():
    x = msa.gauge_r_r_average_and_range_method(CUBE)
    pm = CUBE.mean(axis=(1, 2))
    assert abs(x["r_p"] - (pm.max() - pm.min())) <= 1e-12 and abs(x["pv"] - x["r_p"] * msa.K3[3]) <= 1e-12 and abs(x["r_p"] - 3.95) <= 1e-3
