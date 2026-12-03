"""Quality gates for item [153] Linearity."""
import numpy as np
import statsmodels.api as sm
from scipy import stats

from app.spc import msa

REF = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
BIAS = np.array([0.05, 0.10, 0.18, 0.22, 0.30])


def test_153_1():
    r = msa.linearity(REF, REF + BIAS, process_variation=2.0)
    sxx, sxy = ((REF - 6) ** 2).sum(), ((REF - 6) * (BIAS - BIAS.mean())).sum()
    assert abs(BIAS.mean() - 0.17) <= 1e-9 and abs(sxx - 40) <= 1e-9 and abs(sxy - 1.24) <= 1e-9
    assert abs(r["slope"] - 0.0310) <= 1e-3 and abs(r["intercept"] - (-0.0160)) <= 1e-3 and abs(r["r_squared"] - 0.9907) <= 1e-3 and abs(r["slope_p"] - 0.0004) <= 1e-3


def test_153_2():
    ref = stats.linregress(REF, BIAS)
    r = msa.linearity(REF, REF + BIAS, process_variation=2.0)
    assert abs(r["slope"] - ref.slope) <= 1e-12 and abs(r["intercept"] - ref.intercept) <= 1e-12 and abs(r["slope_p"] - ref.pvalue) <= 1e-12


def test_153_3():
    rng = np.random.default_rng(1533)
    refs = np.repeat(REF, 5)
    reads = refs + 0.03 * refs + rng.normal(0, 0.05, 25)
    r = msa.linearity(refs, reads, process_variation=2.0)
    assert r["n_total"] == 25 and r["averages_only"] is False
    b = reads - refs
    t = b.copy()
    sxx = ((refs - refs.mean()) ** 2).sum()
    se = np.sqrt(((b - (r["intercept"] + r["slope"] * refs)) ** 2).sum() / 23 / sxx)
    assert abs(r["slope_p"] - 2 * stats.t.sf(abs(r["slope"] / se), 23)) <= 1e-12                     # error df = g m - 2 = 23
    a = msa.linearity(REF, REF + BIAS, process_variation=2.0)
    assert a["averages_only"] is True and "averages only" in a["note"]


def test_153_4():
    r = msa.linearity(REF, REF + BIAS, process_variation=2.0)
    assert abs(r["pct_linearity"] - 100 * abs(r["slope"])) <= 1e-12 and abs(r["linearity"] - abs(r["slope"]) * 2.0) <= 1e-12


def test_153_5():
    rng = np.random.default_rng(1535)
    refs = np.repeat(REF, 4)
    reads = refs + 0.02 * refs + 0.1 + rng.normal(0, 0.05, 20)
    r = msa.linearity(refs, reads, process_variation=2.0)
    m = sm.OLS(reads - refs, sm.add_constant(refs)).fit()
    assert abs(r["slope_p"] - m.pvalues[1]) <= 1e-12 and abs(r["intercept_p"] - m.pvalues[0]) <= 1e-12
