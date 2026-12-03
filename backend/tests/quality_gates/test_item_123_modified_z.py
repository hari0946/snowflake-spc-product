"""Quality gates for item [123] Modified z-score."""
import numpy as np
import pytest
from scipy import stats

from app.spc.distribution_checks import modified_z_score as mz

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]


def _m(r):
    return [p["m"] for p in r["points"]]


def test_123_1():
    r = mz(R2, min_n=9)
    assert r["median"] == 12 and r["mad"] == 1 and list(np.abs(np.array(R2) - 12)) == [2, 1, 1, 0, 0, 0, 1, 3, 8]
    m = _m(r)
    assert abs(m[8] - 5.3960) <= 1e-4 and abs(m[7] - 2.0235) <= 1e-4 and abs(m[0] - (-1.3490)) <= 1e-4 and r["points"][8]["flagged"] is True


def test_123_2():
    assert abs(0.6745 - stats.norm.ppf(0.75)) <= 1e-4


def test_123_3():
    r = mz([5.0] * 9 + [9.0], min_n=10)
    assert r["mad"] == 0 and r["scale_used"] == "mean_ad"
    assert all(np.isfinite(p["m"]) for p in r["points"])
    mean_ad = np.mean(np.abs(np.array([5.0] * 9 + [9.0]) - 5.0))
    assert abs(r["points"][-1]["m"] - 4.0 / (1.253314 * mean_ad)) <= 1e-9


def test_123_4():
    for thr in (3.0, 4.0, 5.0):
        mz(R2, threshold=thr, min_n=9)
    for bad in (2.9, 5.1):
        with pytest.raises(ValueError):
            mz(R2, threshold=bad, min_n=9)
    # a reading exactly on the threshold is not flagged: M = 0.6745 * d / MAD = 3.5 needs d = 3.5 / 0.6745 (MAD 1)
    x = [10, 11, 11, 12, 12, 12, 13, 15, 12 + 3.5 / 0.6745]
    r = mz(x, threshold=3.5, min_n=9)
    assert abs(r["points"][-1]["m"] - 3.5) <= 1e-9 and r["points"][-1]["flagged"] is False


def test_123_5():
    a, b = mz(R2, min_n=9), mz([v * 7.0 + 100 for v in R2], min_n=9)
    assert np.allclose(_m(a), _m(b), atol=1e-9)
