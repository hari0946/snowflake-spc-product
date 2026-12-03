"""Quality gates for item [147] Variance components."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from app.spc.inference import variance_components as vc

PARTS = [[10.0, 10.1, 10.2], [12.0, 12.1, 12.2], [13.9, 14.0, 14.1]]


def _c(r, name):
    return next(c for c in r["components"] if c["source"] == name)


def test_147_1():
    r = vc(PARTS)
    assert abs(np.mean([np.mean(p) for p in PARTS]) - 12.0667) <= 1e-3
    assert abs(_c(r, "between")["mean_square"] - 11.41) <= 1e-3 and abs(_c(r, "within")["mean_square"] - 0.01) <= 1e-3
    assert abs(_c(r, "within")["variance"] - 0.01) <= 1e-3 and abs(_c(r, "between")["variance"] - 3.80) <= 1e-3


def test_147_2():
    d = pd.DataFrame({"y": np.concatenate(PARTS), "g": np.repeat([0, 1, 2], 3)})
    m = smf.mixedlm("y ~ 1", d, groups=d["g"]).fit(reml=True)
    r = vc(PARTS)
    assert abs(_c(r, "between")["variance"] - float(m.cov_re.iloc[0, 0])) <= 1e-2 and abs(_c(r, "within")["variance"] - float(m.scale)) <= 1e-4
    msb, msw, n = 11.41, 0.01, 3
    assert abs(_c(r, "between")["variance"] - (msb - msw) / n) <= 1e-3


def test_147_3():
    r = vc(PARTS)
    assert abs(r["total_variance"] - sum(c["variance"] for c in r["components"])) <= 1e-12
    assert abs(sum(c["pct_contribution"] for c in r["components"]) - 100) <= 1e-9
    rng = np.random.default_rng(1473)
    mu = rng.normal(0, 2, 4000)
    data = [list(mu[i] + rng.normal(0, 1, 3)) for i in range(4000)]
    big = vc(data)
    one_reading = np.var(np.array(data).ravel(), ddof=1)
    assert abs(big["total_variance"] - one_reading) / one_reading < 0.03                       # components add up to the variance of one reading


def test_147_4():
    rng = np.random.default_rng(1474)
    lots = rng.normal(0, 1, (4, 3, 2)) + rng.normal(0, 2, (4, 1, 1)) + rng.normal(0, 0.5, (4, 3, 1))
    r = vc([{"nested": [[list(p) for p in lot] for lot in lots]}])
    a, b, n = 4, 3, 2
    g = lots.mean(); lm = lots.mean(axis=(1, 2)); pm = lots.mean(axis=2)
    ms_a = b * n * ((lm - g) ** 2).sum() / (a - 1)
    ms_b = n * ((pm - lm[:, None]) ** 2).sum() / (a * (b - 1))
    ms_e = ((lots - pm[:, :, None]) ** 2).sum() / (a * b * (n - 1))
    assert abs(_c(r, "lot")["mean_square"] - ms_a) <= 1e-9 and abs(_c(r, "part(lot)")["mean_square"] - ms_b) <= 1e-9 and abs(_c(r, "repeat")["mean_square"] - ms_e) <= 1e-9
    assert abs(_c(r, "repeat")["variance"] - ms_e) <= 1e-12 and abs(_c(r, "part(lot)")["variance"] - max(0, (ms_b - ms_e) / n)) <= 1e-9


def test_147_5():
    flat = [[10.0, 10.5, 11.0], [10.1, 10.4, 10.9], [10.05, 10.45, 10.95]]        # group means almost equal: MSB < MSW
    r = vc(flat)
    b = _c(r, "between")
    assert b["variance"] == 0.0 and b["clamped_at_zero"] is True
