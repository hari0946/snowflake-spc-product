"""Quality gates for item [174] Taguchi signal-to-noise ratio."""
import numpy as np
import pytest

from app.spc.supporting import taguchi_signal_to_noise_ratio as sn


def test_174_1():
    y = [10, 12, 11]
    assert abs(np.mean(1 / np.array(y, float) ** 2) - 0.008403) <= 1e-6 and abs(np.mean(np.array(y, float) ** 2) - 121.6667) <= 1e-4
    assert abs(sn(y, "larger")["sn_db"] - 20.7557) <= 1e-4 and abs(sn(y, "smaller")["sn_db"] - (-20.8517)) <= 1e-4
    nom = sn(y, "nominal")
    assert abs(nom["sn_db"] - 20.8279) <= 1e-4 and abs(10 * np.log10(121) - 20.8279) <= 1e-4 and nom["mean"] == 11 and nom["s"] == 1


def test_174_2():
    rng = np.random.default_rng(1742)
    y = rng.uniform(1, 20, 12)
    assert abs(sn(y, "larger")["sn_db"] - (-10 * np.log10(np.mean(1 / y ** 2)))) <= 1e-12
    assert abs(sn(y, "smaller")["sn_db"] - (-10 * np.log10(np.mean(y ** 2)))) <= 1e-12
    assert abs(sn(y, "nominal")["sn_db"] - 10 * np.log10(y.mean() ** 2 / y.var(ddof=1))) <= 1e-12


def test_174_3():
    y = np.array([10.0, 12.0, 11.0])
    assert sn(y + 5, "larger")["sn_db"] > sn(y, "larger")["sn_db"]
    assert sn(y - 5, "smaller")["sn_db"] > sn(y, "smaller")["sn_db"]


def test_174_4():
    y = np.random.default_rng(1744).uniform(5, 15, 8)
    assert abs(sn(y * 37.5, "nominal")["sn_db"] - sn(y, "nominal")["sn_db"]) <= 1e-9


def test_174_5():
    for kind in ("larger", "smaller", "nominal"):
        assert sn([10, 12, 11], kind)["type"] == kind
    with pytest.raises(ValueError):
        sn([10, 12, 11], "bogus")
