import numpy as np
import pytest
from scipy import stats

from app.errors import InsufficientData, PreconditionFailed
from app.spc import multivariate as mv
from tests.helpers import assert_close

S = np.array([[2.5, 1.124], [1.124, 0.796]])
MU = np.array([13.5, 6.59])
S2 = np.array([[1.0, 0.5], [0.5, 1.0]])
SG = np.array([[2.5, 1.2], [1.2, 2.0]])


def t2(dev, cov):
    inv, _ = mv.inverse(cov)
    return float(mv.quad(np.array([dev]), inv)[0])


def test_12_individual_row_example():
    assert_close(t2([2.5, -1.59], S), 27.8425, 0.05)
    u1, u2 = mv.t2_limits_individual(10, 2)
    assert_close(u1, 6.6052, 1e-3) and assert_close(u2, 33.5304, 1e-3)
    assert 27.84 < u2 and 27.84 > u1                                            # new point: Phase II applies, no signal
    u1, u2 = mv.t2_limits_individual(50, 2)
    assert_close(u2, 13.9674, 1e-3) and assert_close(u1, 10.6848, 1e-3)


def test_12_fit_score_contributions_and_edges():
    rng = np.random.default_rng(1)
    x = rng.multivariate_normal(MU, S, size=40)
    r = mv.hotelling_t2_individual_readings(x, [[16, 5], [13.5, 6.6]])
    assert r.m == 40 and r.p == 2 and len(r.t2_baseline) == 40 and r.t2_new[0] > r.t2_new[1]
    assert len(r.contributions_new[0]) == 2
    one = mv.hotelling_t2_individual_readings(x[:, :1], [[20.0]])
    assert one.contributions_new[0][0] == pytest.approx(one.t2_new[0])
    sd = mv.hotelling_t2_individual_readings(x, None, cov_method="successive_differences")
    assert sd.cov.shape == (2, 2) and not np.allclose(sd.cov, r.cov)
    with pytest.raises(InsufficientData):
        mv.hotelling_t2_individual_readings(x[:3])                              # m <= p + 1
    dup = np.column_stack([x[:, 0], x[:, 1], x[:, 0] - x[:, 1]])
    with pytest.raises(PreconditionFailed) as e:
        mv.hotelling_t2_individual_readings(dup)
    assert e.value.code == "SINGULAR_COVARIANCE" and e.value.status_code == 409
    # scale invariance
    scaled = x * np.array([1e6, 1e-6])
    assert np.allclose(mv.hotelling_t2_individual_readings(scaled).t2_baseline, mv.hotelling_t2_individual_readings(x).t2_baseline, rtol=1e-6)


def test_13_subgroup_row_example():
    u1, u2, df2 = mv.t2_limits_subgroups(20, 5, 2)
    assert df2 == 79
    assert_close(u2, 13.5681, 1e-3) and assert_close(u1, 12.2759, 1e-3)
    assert_close(5 * t2([0.6, 0.4], SG), 0.7640, 1e-3)
    assert_close(5 * t2([3, -2], SG), 59.55, 1e-2) and 59.55 > u2
    with pytest.raises(InsufficientData):
        mv.t2_limits_subgroups(2, 2, 3)                                         # m n - m - p + 1 = 0


def test_13_function_unequal_sizes_and_target():
    rng = np.random.default_rng(2)
    groups = [rng.multivariate_normal([0, 0], SG, size=5) for _ in range(20)]
    r = mv.hotelling_t2_subgroups_phase_ii(groups, [rng.multivariate_normal([3, 3], SG, size=5)])
    assert r.df2 == 79 and r.approximate is False and r.t2_new[0] > r.ucl_phase2 and len(r.t2_baseline) == 20
    assert len(r.contributions_new[0]) == 2
    groups[0] = groups[0][:4]
    assert mv.hotelling_t2_subgroups_phase_ii(groups).approximate is True
    assert mv.hotelling_t2_subgroups_phase_ii(groups[1:], target=[0, 0]).approximate is True


def test_14_mewma_row_example():
    r = mv.mewma([[1.0, 0.8], [1.2, 0.9]], [0, 0], S2, 0.2)
    assert_close(r.z[0][0], 0.2) and assert_close(r.z[0][1], 0.16) and assert_close(r.z[1][0], 0.4) and assert_close(r.z[1][1], 0.308)
    assert_close(r.t2[0], 1.12, 1e-3) and assert_close(r.t2[1], 2.6761, 1e-3)
    assert not r.signal.any() and r.H == 9.65 and r.h_source == "table"
    assert_close(mv.mewma([[1.0, 0.8]], [0, 0], S2, 1.0, H=9).t2[0], t2([1.0, 0.8], S2), 1e-9)       # lambda = 1 -> Hotelling T2
    assert mv.mewma([[5.0, 5.0]] * 3, [0, 0], S2, 0.2).signal[-1]
    rs = mv.mewma([[1.0, 0.8]] * 3, [0, 0], S2, 0.2, restarts=[2])
    assert rs.t2[2] == pytest.approx(rs.t2[0])                                  # restart: Z = 0 and i = 1 again


def test_14_edges():
    for lam in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            mv.mewma([[1, 1]], [0, 0], S2, lam)
    with pytest.raises(PreconditionFailed) as e:
        mv.mewma([[1, 1]], [0, 0], S2, 0.3)                                     # no table entry
    assert e.value.code == "NO_DESIGN_LIMIT"
    with pytest.raises(PreconditionFailed):
        mv.mewma([[1, 1]], [0, 0], np.ones((2, 2)), 0.2, H=9)


def test_15_mcusum_row_example():
    r = mv.mcusum_crosier([[1.0, 0.8], [1.2, 0.9], [1.1, 1.0]], [0, 0], S2)
    assert_close(r.c[0], 1.0583, 1e-3)
    assert_close(r.y[0], 0.5583, 1e-3) and assert_close(r.y[1], 1.3068, 1e-3) and assert_close(r.y[2], 2.0168, 1e-3)
    assert_close(r.s[0][0], 0.5275, 1e-3) and assert_close(r.s[1][0], 1.2495, 1e-3)
    assert not r.signal.any() and r.h == 5.5 and r.direction_estimate is None
    b = mv.mcusum_crosier([[0.1, 0.1]], [0, 0], S2)
    assert_close(b.c[0], 0.1155, 1e-3) and b.y[0] == 0 and not b.s.any()
    z = mv.mcusum_crosier([[0.0, 0.0]], [0, 0], S2)
    assert z.c[0] == 0 and z.y[0] == 0
    big = mv.mcusum_crosier([[2.0, 2.0]] * 5, [0, 0], S2)
    assert big.signal.any() and np.linalg.norm(big.direction_estimate) == pytest.approx(1.0)
    assert mv.mcusum_crosier([[2.0, 2.0]] * 3, [0, 0], S2, restarts=[2]).y[2] == pytest.approx(mv.mcusum_crosier([[2.0, 2.0]], [0, 0], S2).y[0])
    with pytest.raises(ValueError):
        mv.mcusum_crosier([[1, 1]], [0, 0], S2, k=0)
    with pytest.raises(PreconditionFailed):
        mv.mcusum_crosier([[1, 1]], [0, 0], S2, k=0.7)


def test_16_pca_row_example():
    m = mv.pca_model_from_moments(MU, S, 10, "covariance", a=1)
    assert_close(m.eigenvalues[0], 3.0584, 1e-3) and assert_close(m.eigenvalues[1], 0.2376, 1e-3)
    assert_close(m.loadings[0, 0], 0.8956, 1e-3) and assert_close(m.loadings[1, 0], 0.4449, 1e-3)
    assert_close(m.t2_ucl, 18.4388, 1e-3)
    assert_close(m.spe_ucl, 2.1382, 1e-3)
    s = mv.pca_score(m, [[16, 5], [13.5 + 0.8956, 6.59 + 0.4449]])
    assert_close(s["t2"][0], 0.7669, 1e-3)
    assert_close(s["spe"][0], 6.4327, 1e-3) and s["spe"][0] > m.spe_ucl and s["t2"][0] < m.t2_ucl
    assert s["spe"][1] < 1e-5                                                    # on the first loading direction


def test_16_fit_edges():
    rng = np.random.default_rng(3)
    x = rng.multivariate_normal(MU, S, size=50)
    x3 = np.column_stack([x, np.full(50, 4.0)])                                  # zero-variance parameter
    model, sc = mv.pca_charts_t2_and_spe(x3, [[13.5, 6.6, 4.0]])
    assert model.excluded == [2] and model.p == 2 and sc["t2"].shape == (1,)
    full, _ = mv.pca_charts_t2_and_spe(x, a=2)
    assert full.a == 2 and full.spe_ucl is None
    assert abs(sum(full.explained_variance) - 1) < 1e-12
    assert all(full.loadings[np.argmax(np.abs(full.loadings[:, j])), j] > 0 for j in range(2))
    auto, _ = mv.pca_charts_t2_and_spe(x)
    assert auto.a == 2 or auto.a == 1
    with pytest.raises(InsufficientData):
        mv.pca_charts_t2_and_spe(np.full((5, 2), 1.0))


def test_17_generalized_variance_row_example():
    b1, b2 = mv.gv_constants(5, 2)
    assert b1 == pytest.approx(0.75) and b2 == pytest.approx(0.84375)
    lim = mv.gv_limits(3.56, 5, 2)
    assert_close(lim.cl, 2.67, 1e-3)
    assert_close(lim.ucl, 12.4802, 1e-3) and lim.lcl == 0.0 and lim.lcl_is_clamped
    with pytest.raises(ValueError):
        mv.gv_constants(2, 2)
    p = mv.gv_limits(3.56, 5, 2, "probability")
    assert p.ucl > lim.ucl and p.lcl > 0
    with pytest.raises(ValueError):
        mv.gv_limits(3.56, 5, 3, "probability")


def test_17_chart():
    rng = np.random.default_rng(4)
    groups = [rng.multivariate_normal([0, 0], SG, size=5) for _ in range(30)]
    c = mv.generalized_variance_chart(groups)
    assert len(c.det_s) == 30 and c.limits.det_sigma == pytest.approx(np.linalg.det(sum(np.cov(g, rowvar=False) for g in groups) / 30) / 0.75)
    wide = mv.generalized_variance_chart(groups + [rng.multivariate_normal([0, 0], SG * 20, size=5)], det_sigma=3.56)
    assert wide.in_control is False
    col = [np.column_stack([g[:, 0], g[:, 0] * 2]) for g in groups]
    with pytest.raises(PreconditionFailed):
        mv.generalized_variance_chart(col)


def test_18_mahalanobis():
    rng = np.random.default_rng(5)
    ref = rng.multivariate_normal(MU, S, size=10)
    mom, pts = mv.mahalanobis_distance(ref, [list(ref.mean(axis=0))])
    assert mom["m"] == 10 and len(pts) == 11 and pts[-1].d2 < 1e-9 and pts[-1].cutoff_type == "f" and pts[0].cutoff_type == "beta"
    _, big = mv.mahalanobis_distance(ref, [[16, 5]], cutoff="chi2")
    assert big[-1].cutoff == pytest.approx(11.8290, abs=1e-3) and big[-1].cutoff_type == "chi2"
    # row example on the moments
    assert_close(t2([2.5, -1.59], S), 27.8425, 0.05)
    assert 27.8425 < 33.5304 and 27.8425 > stats.chi2.ppf(0.9973, 2)
    with pytest.raises(InsufficientData):
        mv.mahalanobis_distance(ref[:3])


def test_19_mcp_row_example_pieces():
    c = stats.chi2.ppf(0.9973, 2)
    assert_close(c, 11.8290, 1e-3)
    assert_close(np.pi * c * np.sqrt(3.56), 70.1170, 1e-3)
    assert_close(np.pi * 5.5 * 2.5, 43.1969, 1e-3)
    assert_close(5.5 * 2.5 / (c * np.sqrt(3.56)), 0.6161, 1e-3)
    assert_close(9 / c, 0.7608, 1e-3)


def test_19_mcp_function():
    rng = np.random.default_rng(6)
    x = rng.multivariate_normal([13.5, 6.5], SG, size=400)
    r = mv.multivariate_capability_mcp(x, [8, 4], [19, 9])
    cov = np.cov(x, rowvar=False)
    assert r.mcp == pytest.approx(5.5 * 2.5 / (stats.chi2.ppf(0.9973, 2) * np.sqrt(np.linalg.det(cov))), rel=1e-9)
    assert r.mcpm <= r.mcp and r.method == "taam_ellipsoid" and 0 <= r.expected_ppm_joint <= 1e6 and len(r.per_param) == 2
    off = mv.multivariate_capability_mcp(x + [3, 0], [8, 4], [19, 9])
    assert off.mcpm < off.mcp and off.expected_ppm_joint > r.expected_ppm_joint
    one = mv.multivariate_capability_mcp(x, [8, None], [19, 9])
    assert one.mcp is None and one.mcpm is None and "MCP_UNDEFINED_ONE_SIDED" in one.warnings and one.expected_ppm_joint >= 0
    assert one.per_param[1]["pp"] is None and one.per_param[1]["ppk"] is not None
    for bad in (([8], [19]), ([19, 4], [8, 9]), ([None, 4], [None, 9])):
        with pytest.raises(ValueError):
            mv.multivariate_capability_mcp(x, *bad)
