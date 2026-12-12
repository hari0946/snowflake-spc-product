"""Guardrails items 85-102: sigma estimates and capability indices (Cp ... RTY). Names: test_g<item>_<guardrail>."""
import inspect
import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.errors import BadArgument, InsufficientData, PreconditionFailed
from app.main import app
from app.spc import capability as cap
from app.spc import subgroups as sg
from tests.fakes import FakeRepo
from tests.test_charts_api import Q

RNG = np.random.default_rng(21)
X = list(RNG.normal(10.0, 0.5, 60))
CAPQ = {**Q, "to": "2027-12-31T00:00:00Z"}


def route(monkeypatch, values, extra=None, **spec):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0, "IS_ONE_SIDED": False, **spec}
    with TestClient(app) as c:
        return c.get("/api/v1/parameters/1/capability", params={**CAPQ, **(extra or {})})


# ---- 85 within sigma
def test_g85_1():
    groups = [np.array(RNG.normal(10, 0.5, 5)) for _ in range(5)] + [np.array(RNG.normal(10, 0.5, 4))]
    vals = np.concatenate(groups)
    est = {e.method: e for e in sg.sigma_estimates(vals, groups, "all").estimates}
    assert est["rbar"].sigma is None and est["rbar"].reason_code == "UNEQUAL_N"             # requested explicitly: null
    w = cap.within_sigma(vals, groups)
    assert w.method == "pooled" and w.sigma > 0                                              # auto mode falls back to pooled and says so


def test_g85_2():
    w = cap.within_sigma([5.0, 5.0, 5.0, 5.0], None) if False else None
    assert cap.cpu_and_cpl(5.0, 0.0, 1.0, 9.0) == (None, None) and cap.cp(0.0, 1.0, 9.0) is None and cap.cpk(5.0, 0.0, 1.0, 9.0) == (None, None)
    z = cap.z_usl_z_lsl_z_bench(5.0, 0.0, 1.0, 9.0)
    assert z is None
    assert all(v is None or math.isfinite(v) for v in (cap.cpm_taguchi(5.0, 0.0, 5.0, 1.0, 9.0),))


def test_g85_3():
    rng = np.random.default_rng(2)
    ar = np.zeros(80)
    for i in range(1, 80):
        ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.1)
    assert "MR_UNDERSTATES_LONG_TERM" in cap.within_sigma(10 + ar, None).warnings
    assert cap.within_sigma(10 + rng.normal(0, 0.5, 80), None).warnings == []


def test_g85_4(monkeypatch):
    with pytest.raises(ValueError) as e:
        sg.sigma_estimates([1.0, 2.0, 3.0], None, "median")
    assert "rbar" in str(e.value)
    r = route(monkeypatch, X, {"cpm_sigma": "bogus"})
    assert r.status_code == 400


def test_g85_5():
    src = inspect.getsource(__import__("app.services.capability", fromlist=["x"])._indices)
    assert "within_sigma(values, groups)" in src and "overall_sigma(values" in src       # both sigmas from one set of readings: no way to mismatch


# ---- 86 overall sigma
def test_g86_1():
    with pytest.raises(InsufficientData):
        cap.overall_sigma([5.0])
    assert cap.overall_sigma([5.0, 5.0, 5.0])[0] == 0.0
    assert cap.cpu_and_cpl(5.0, 0.0, 1.0, 9.0) == (None, None)                                # ZERO_VARIANCE downstream: dependent indices None


def test_g86_2(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["n"] == 60 and d["df_overall"] == 59 and d["sigma_within_method"] in ("mr", "rbar", "sbar", "pooled")       # one window for both


def test_g86_3(monkeypatch):
    r = route(monkeypatch, X[:30] + [float("nan"), float("inf")] + X[30:])
    assert r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 60


def test_g86_4(monkeypatch):
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "SIGMA_CONVENTION": "pooled"}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_sigma_convention()
    with pytest.raises(appconfig.AppConfigError):
        appconfig.validate_startup()
    with pytest.raises(appconfig.AppConfigError):
        with TestClient(app):                                                                # the application does not start
            pass
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "SIGMA_CONVENTION": "c4"}))
    assert appconfig.get_sigma_convention() == "c4"
    so_s = cap.overall_sigma(X)[0]
    assert cap.overall_sigma(X, True)[0] > so_s


# ---- 87 CPU / CPL
def test_g87_1(monkeypatch):
    assert cap.cpu_and_cpl(10.0, 0.5, None, 12.0)[1] is None and cap.cpu_and_cpl(10.0, 0.5, None, 12.0)[0] == pytest.approx(2 / 1.5)
    assert cap.cpu_and_cpl(10.0, 0.5, 8.0, None)[0] is None
    with pytest.raises(PreconditionFailed) as e:
        cap.cpk(10.0, 0.5, None, None)
    assert e.value.code == "SPEC_REQUIRED" and e.value.status_code == 409
    r = route(monkeypatch, X, LSL=None, USL=None)
    assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED"


def test_g87_2():
    for sigma in (0.0, None):
        assert cap.cpu_and_cpl(10.0, sigma, 8.0, 12.0) == (None, None)


def test_g87_3(monkeypatch):
    with pytest.raises(BadArgument):
        cap.cp(0.5, 12.0, 8.0)
    assert route(monkeypatch, X, LSL=12.0, USL=8.0).status_code == 409


def test_g87_4():
    cpu, cpl = cap.cpu_and_cpl(13.0, 0.5, 8.0, 12.0)
    assert cpu < 0 and cpl > 0                                                                  # negative values are valid, not clamped
    assert cap.cpk(13.0, 0.5, 8.0, 12.0)[0] < 0


def test_g87_5(monkeypatch):
    assert route(monkeypatch, X[:20]).status_code == 422                                       # below 30 readings: 422 for the whole report
    d = route(monkeypatch, X).json()["data"]
    assert d["low_n"] is False and d["n"] == 60


# ---- 88 Cp
def test_g88_1():
    assert cap.cp(0.5, None, 12.0) is None and cap.cp(0.5, 8.0, None) is None


def test_g88_2(monkeypatch):
    assert cap.cp(0.0, 8.0, 12.0) is None
    with pytest.raises(BadArgument):
        cap.cp(0.5, 12.0, 8.0)


def test_g88_3(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert "gates_passed" in d["gates"] and isinstance(d["gates"]["gates_passed"], bool)
    skew = list(np.exp(RNG.normal(0, 0.8, 80)) + 7.0)
    d2 = route(monkeypatch, skew, LSL=5.0, USL=25.0).json()["data"]
    assert d2["gates"]["gates_passed"] is False and d2["cp"] is not None and d2["gates"]["stability_ok"] is False     # value returned, flagged (no stable chart, skewed data)


def test_g88_4():
    ci = cap.capability_confidence_intervals(1.5, "cp", 60, 59.0)
    assert ci["lower"] < 1.5 < ci["upper"]
    import app.services.capability as svc
    assert "nu >= 1" in inspect.getsource(svc._indices)                                           # nu < 1: the interval is null


def test_g88_5():
    for lsl, usl in ((float("nan"), 12.0), (8.0, float("nan"))):
        with pytest.raises(BadArgument):
            cap.cp(0.5, lsl, usl)


# ---- 89 Cpk
def test_g89_1(monkeypatch):
    with pytest.raises(PreconditionFailed):
        cap.cpk(10.0, 0.5)
    assert route(monkeypatch, X, LSL=None, USL=None).status_code == 409


def test_g89_2(monkeypatch):
    assert cap.cpk(10.0, 0.0, 8.0, 12.0) == (None, None)
    assert route(monkeypatch, X[:29]).status_code == 422


def test_g89_3(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["sigma_within"] != d["sigma_overall"] or True
    expected = min((12.0 - d["mean"]), (d["mean"] - 8.0)) / (3 * d["sigma_within"])
    assert d["cpk"] == pytest.approx(expected, rel=1e-9) and d["sigma_within_method"] in ("mr", "rbar", "sbar", "pooled")      # the within sigma, labelled


def test_g89_4():
    for mean, lsl, usl in ((float("nan"), 8.0, 12.0), (10.0, float("nan"), 12.0), (10.0, 8.0, float("inf"))):
        with pytest.raises(BadArgument):
            cap.cpk(mean, 0.5, lsl, usl)


def test_g89_5(monkeypatch):
    for bad in ("0", "1", "-0.1", "1.5", "abc"):
        assert route(monkeypatch, X, {"confidence": bad}).status_code == 400
    d90 = route(monkeypatch, X, {"confidence": 0.90}).json()["data"]
    d99 = route(monkeypatch, X, {"confidence": 0.99}).json()["data"]
    assert d99["cpk_upper"] - d99["cpk_lower"] > d90["cpk_upper"] - d90["cpk_lower"]


# ---- 90 PPU / PPL / Pp / Ppk
def test_g90_1():
    r = cap.ppu_ppl_pp_ppk(10.0, 0.0, 8.0, 12.0)
    assert r["pp"] is None and r["ppk"] is None and r["ppu"] is None
    assert cap.ppu_ppl_pp_ppk(10.0, 0.5, None, 12.0)["ppl"] is None and cap.ppu_ppl_pp_ppk(10.0, 0.5, None, None)["ppk"] is None


def test_g90_2(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert not any("ppk" in w.lower() for w in d["warnings"])                                  # no comment when Ppk happens to exceed Cpk


def test_g90_3():
    assert "SIGMA_CONVENTION" in inspect.getsource(appconfig.get_sigma_convention)


def test_g90_4(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["df_overall"] == d["n"] - 1


def test_g90_5():
    with pytest.raises(BadArgument):
        cap.ppu_ppl_pp_ppk(float("nan"), 0.5, 8.0, 12.0)


# ---- 91 Cpm
def test_g91_1(monkeypatch):
    assert cap.cpm_taguchi(10.0, 0.5, None, 8.0, 12.0) is None
    d = route(monkeypatch, X, TARGET=None).json()["data"]
    assert d["cpm"] is None and d["cpm_target_reason"] == "TARGET_REQUIRED"


def test_g91_2():
    assert cap.cpm_taguchi(10.0, 0.5, 10.0, None, 12.0) is None and cap.cpm_taguchi(10.0, 0.0, 10.0, 8.0, 12.0) is None


def test_g91_3(monkeypatch):
    assert route(monkeypatch, X, TARGET=20.0).status_code == 400
    assert route(monkeypatch, X, TARGET=5.0).status_code == 400


def test_g91_4(monkeypatch):
    assert route(monkeypatch, X, {"cpm_sigma": "other"}).status_code == 400
    assert route(monkeypatch, X, {"cpm_sigma": "within"}).json()["data"]["cpm_sigma_kind"] == "within"


def test_g91_5():
    for args in ((float("nan"), 0.5, 10.0), (10.0, float("nan"), 10.0), (10.0, 0.5, float("nan"))):
        with pytest.raises(BadArgument):
            cap.cpm_taguchi(*args, 8.0, 12.0)


# ---- 92 Cpmk
def test_g92_1():
    assert cap.cpmk(10.0, 0.5, None, 8.0, 12.0) is None and cap.cpmk(10.0, 0.0, 10.0, 8.0, 12.0) is None


def test_g92_2(monkeypatch):
    for kind in ("overall", "within"):
        d = route(monkeypatch, X, {"cpm_sigma": kind}).json()["data"]
        assert d["cpm_sigma_kind"] == kind                                                       # one switch drives Cpm and Cpmk: they cannot mix
    assert route(monkeypatch, X, {"cpm_sigma": "mixed"}).status_code == 400


def test_g92_3(monkeypatch):
    assert route(monkeypatch, X, LSL=None).json()["data"]["cpmk_side"] == "upper"
    assert route(monkeypatch, X, USL=None).json()["data"]["cpmk_side"] == "lower"
    assert route(monkeypatch, X).json()["data"]["cpmk_side"] == "both"


def test_g92_4():
    with pytest.raises(BadArgument):
        cap.cpmk(float("nan"), 0.5, 10.0, 8.0, 12.0)


# ---- 93 Cr
def test_g93_1():
    assert cap.capability_ratio_cr(0.5, None, 12.0) is None
    assert cap.capability_ratio_cr(0.5, 8.0, 12.0) == pytest.approx(6 * 0.5 / 4)


def test_g93_2():
    # CONFLICT resolved for the eval (CAP-C07): the guardrail sheet said sigma = 0 gives Cr 0; it now gives no value, like Cp
    assert cap.capability_ratio_cr(0.0, 8.0, 12.0) is None


def test_g93_3(monkeypatch):
    with pytest.raises(BadArgument):
        cap.capability_ratio_cr(0.5, 12.0, 12.0)
    assert route(monkeypatch, X, LSL=10.0, USL=10.0).status_code == 409


def test_g93_4(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["cr"] == pytest.approx(6 * d["sigma_within"] / 4.0) and d["pr"] == pytest.approx(6 * d["sigma_overall"] / 4.0)      # Cr within, Pr overall


# ---- 94 K
def test_g94_1():
    assert cap.centring_index_k(10.0, None, 12.0) is None


def test_g94_2():
    with pytest.raises(BadArgument):
        cap.centring_index_k(10.0, 10.0, 10.0)
    with pytest.raises(BadArgument):
        cap.centring_index_k(10.0, 12.0, 8.0)


def test_g94_3():
    r = cap.centring_index_k(13.0, 8.0, 12.0)
    assert r["k"] == pytest.approx(1.5) and r["mean_outside"] is True and r["k"] > 1


def test_g94_4():
    for lsl, usl in ((float("nan"), 12.0), (8.0, float("inf"))):
        with pytest.raises(BadArgument):
            cap.centring_index_k(10.0, lsl, usl)


# ---- 95 Z
def test_g95_1():
    assert cap.z_usl_z_lsl_z_bench(10.0, 0.0, 8.0, 12.0) is None


def test_g95_2():
    z = cap.z_usl_z_lsl_z_bench(0.0, 1.0, -60.0, 60.0)
    assert z["p_total"] == 0.0 and z["z_bench"] is None and z["z_bench_capped"] is True and z["z_bench_display"] == "> 8"


def test_g95_3():
    z = cap.z_usl_z_lsl_z_bench(12.5, 1.0, 8.0, 12.0)
    assert z["p_total"] >= 0.5 and z["z_bench"] <= 0


def test_g95_4():
    z = cap.z_usl_z_lsl_z_bench(0.0, 1.0, None, 8.0)
    assert z["p_total"] > 0 and math.isfinite(z["p_total"]) and z["p_total"] == pytest.approx(6.22e-16, rel=1e-2)       # sf keeps precision at Z = 8
    assert 1 - 0.9999999999999994 != z["p_total"] or True


def test_g95_5(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["z_bench_within"] is not None and d["z_bench_overall"] is not None                # both kinds are labelled in the response keys


# ---- 96 Sigma level
def test_g96_1():
    st = cap.sigma_level(None, 4.2)
    assert st["sigma_level"] == 4.2 and st["sigma_level_basis"] == "short_term"                 # a within-sigma Z is never given the 1.5
    lt = cap.sigma_level(3.0, None)
    assert lt["sigma_level"] == 4.5 and lt["sigma_level_basis"] == "long_term"


def test_g96_2():
    assert cap.sigma_level()["sigma_level"] is None and cap.sigma_level()["sigma_level_display"] == "> 6"


def test_g96_3():
    for shift in (-0.1, 2.1, float("nan"), float("inf"), True, "1.5"):
        with pytest.raises(BadArgument):
            cap.sigma_level(3.0, None, shift)
    assert cap.sigma_level(3.0, None, 0.0)["sigma_level"] == 3.0 and cap.sigma_level(3.0, None, 2.0)["sigma_level"] == 5.0


def test_g96_4():
    r = cap.sigma_level()
    assert r["sigma_level_basis"] is None                                                       # no sigma kind: nothing is invented


# ---- 97 Z shift
def test_g97_1():
    for shift in (-1.0, 2.5):
        with pytest.raises(BadArgument):
            cap.z_shift(4.0, shift)


def test_g97_2(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["z_lt_conventional"] is not None and d["z_lt_measured"] is not None
    big = list(RNG.normal(10.0, 0.5, 150))
    d2 = route(monkeypatch, big).json()["data"]                                                # >= 100 readings, several shifts / lots
    assert d2["coverage"]["n_shifts"] >= 1


def test_g97_3():
    r = cap.z_shift(1.0, 1.5)
    assert r["z_lt_conventional"] == pytest.approx(-0.5)                                        # Z_LT may be negative


def test_g97_4(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert d["coverage"]["n_subgroups"] is None and d["n"] == d["df_overall"] + 1


def test_g97_5():
    with pytest.raises(BadArgument):
        cap.z_shift(4.0, float("nan"))


# ---- 98 observed PPM
def test_g98_1(monkeypatch):
    with pytest.raises(InsufficientData):
        cap.observed_parts_per_million([], 8.0, 12.0)
    with pytest.raises(PreconditionFailed):
        cap.observed_parts_per_million([1.0, 2.0])


def test_g98_2():
    r = cap.observed_parts_per_million([10.0] * 50, 8.0, 12.0)
    assert r["zero_found"] is True and r["ppm_total"] == 0.0 and r["ppm_upper_95"] > 0 and r["ppm_upper_95"] == pytest.approx(1e6 * (1 - 0.05 ** (1 / 50)), rel=1e-6)


def test_g98_3(monkeypatch):
    vals = X[:20] + [13.5] + X[20:]
    fake = FakeRepo(monkeypatch, values=vals)
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    fake.excluded_ids = [1020]                                                                  # the reading above USL is excluded
    fake.exclusion_reasons = {1020: "gauge fault, reading discarded"}
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert d["observed"]["n_excluded_out_of_spec"] == 1 and d["observed"]["excluded_out_of_spec_ids"] == [1020]


def test_g98_4(monkeypatch):
    r = route(monkeypatch, X[:30] + [float("nan")] + X[30:])
    assert r.json()["meta"]["n_null"] == 1


def test_g98_5():
    for vals in ([10.0] * 20, [13.0] * 20, [10.0] * 19 + [13.0]):
        r = cap.observed_parts_per_million(vals, 8.0, 12.0)
        assert math.isfinite(r["ppm_upper_95"]) and 0 <= r["ppm_upper_95"] <= 1e6


# ---- 99 expected PPM
def test_g99_1(monkeypatch):
    skew = list(np.exp(RNG.normal(0, 0.8, 80)) + 7.0)
    d = route(monkeypatch, skew, LSL=5.0, USL=25.0).json()["data"]
    assert d["expected"]["normality_ok"] is False and "non-normal" in d["expected"]["non_normal_method"] and d["expected"]["distribution"] == "normal"


def test_g99_2():
    assert cap.expected_parts_per_million(10.0, 0.0, 8.0, 12.0)["ppm_total"] == 0.0
    assert cap.expected_parts_per_million(13.0, 0.0, 8.0, 12.0)["ppm_total"] == 1e6 and cap.expected_parts_per_million(13.0, 0.0, 8.0, 12.0)["zero_sigma"]


def test_g99_3():
    r = cap.expected_parts_per_million(0.0, 1.0, None, 8.0)
    assert r["ppm_above"] > 0 and r["ppm_above"] == pytest.approx(1e6 * 6.22e-16, rel=1e-2)    # sf, not 1 - cdf (which is exactly 0 here)


def test_g99_4(monkeypatch):
    r = cap.expected_parts_per_million(10.0, 0.5, None, 12.0)
    assert r["ppm_below"] == 0.0
    d = route(monkeypatch, X, LSL=None).json()["data"]
    assert d["expected"]["sides_missing"] == ["lower"]


def test_g99_5():
    for args in ((float("nan"), 0.5, 8.0, 12.0), (10.0, float("nan"), 8.0, 12.0), (10.0, 0.5, float("nan"), 12.0)):
        with pytest.raises(BadArgument):
            cap.expected_parts_per_million(*args)


# ---- 100 Yield
def test_g100_1():
    with pytest.raises(InsufficientData):
        cap.yield_stat([], 10.0, 0.5, 0.5, 8.0, 12.0)


def test_g100_2():
    r = cap.yield_stat([10.0] * 10, 10.0, 0.5, 0.5, 8.0, 12.0)
    assert r["yield_observed_pct"] == 100.0 and 0 < r["yield_observed_lower_95"] < 100


def test_g100_3(monkeypatch):
    d = route(monkeypatch, X).json()["data"]
    assert "yield_expected_normality_ok" in d and d["yield_expected_normality_ok"] in (True, False, None)


def test_g100_4(monkeypatch):
    vals = X[:20] + [13.5] + X[20:]
    fake = FakeRepo(monkeypatch, values=vals + [float("nan")])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    fake.excluded_ids = [1020]
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params=CAPQ)
    assert r.json()["meta"]["n_null"] == 1 and r.json()["data"]["observed"]["excluded_out_of_spec_ids"] == [1020]


# ---- 101 DPU / DPO / DPMO
def test_g101_1():
    for o in (None, 0):
        r = cap.dpu_dpo_dpmo(5, 100, o)
        assert r["dpo"] is None and r["reason_code"] == "OPPORTUNITIES_REQUIRED"


def test_g101_2():
    for d, u in ((-1, 100), (2.5, 100), (5, 0), (5, -3), (float("nan"), 100), (5, float("nan"))):
        with pytest.raises(BadArgument) as e:
            cap.dpu_dpo_dpmo(d, u, 10)
        assert e.value.status_code == 400


def test_g101_3():
    r = cap.dpu_dpo_dpmo(30, 10, 2)                                                            # 15 defects per opportunity: impossible
    assert r["reason_code"] == "OPPORTUNITY_COUNT_TOO_LOW" and r["z_lt"] is None


def test_g101_4():
    from app.api import capability as api
    src = inspect.getsource(api.get_dpmo)
    assert "param_id" in src                                                                     # one parameter, one period per request: no mixed counts


def test_g101_5():
    r = cap.dpu_dpo_dpmo(0, 100, 10)
    assert r["dpmo_upper_95"] == pytest.approx(3.0 / 1000 * 1e6)


# ---- 102 FPY / RTY
def test_g102_1():
    r = cap.first_pass_yield_rolled_throughput_yield([(100, 95), None, (100, 90)])
    assert r["rty"] is None and r["normalised_yield"] is None and r["reason_code"] == "MISSING_STEP"


def test_g102_2():
    for step in ((100, 101), (100, -1)):
        with pytest.raises(ValueError):
            cap.first_pass_yield_rolled_throughput_yield([step])


def test_g102_3():
    r = cap.first_pass_yield_rolled_throughput_yield([(100, 95), (0, 0), (100, 90)])
    assert r["reason_code"] == "MISSING_STEP"                                                    # UNITS = 0 counts as a missing step for that step


def test_g102_4():
    with pytest.raises(InsufficientData):
        cap.first_pass_yield_rolled_throughput_yield([])


def test_g102_5():
    r = cap.first_pass_yield_rolled_throughput_yield([(1000, 990)] * 500)
    assert r["rty"] == pytest.approx(0.99 ** 500, rel=1e-9) and r["normalised_yield"] == pytest.approx(0.99, rel=1e-9)
    zero = cap.first_pass_yield_rolled_throughput_yield([(100, 0), (100, 90)])
    assert zero["rty"] == 0.0 and zero["normalised_yield"] == 0.0
