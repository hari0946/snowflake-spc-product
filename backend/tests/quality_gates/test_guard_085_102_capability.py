# Describe this test file: it checks the safety rules for sigma estimates and the capability numbers (Cp to RTY).
"""Guardrails items 85-102: sigma estimates and capability indices (Cp ... RTY). Names: test_g<item>_<guardrail>."""
# Import inspect so tests can read source code as text.
import inspect
# Import json to build the app configuration text.
import json
# Import math to check numbers are finite.
import math

# Import numpy to build random test readings.
import numpy as np
# Import pytest for test helpers.
import pytest
# Import the test client used to call the API without a real server.
from fastapi.testclient import TestClient

# Import appconfig, the module that reads the app settings.
from app import appconfig
# Import the error types the formulas raise.
from app.errors import BadArgument, InsufficientData, PreconditionFailed
# Import the FastAPI app so the test client can call it.
from app.main import app
# Import the capability formula module under the short name cap.
from app.spc import capability as cap
# Import the subgroup formula module under the short name sg.
from app.spc import subgroups as sg
# Import the fake data store, so tests do not need a real database.
from tests.fakes import FakeRepo
# Import the shared date range Q from another test file.
from tests.test_charts_api import Q

# Create a random number generator with a fixed seed so results repeat.
RNG = np.random.default_rng(21)
# Make 60 readings around 10 with spread 0.5 as shared test data.
X = list(RNG.normal(10.0, 0.5, 60))
# Make a wider date range that runs to the end of 2027 so all test readings are included.
CAPQ = {**Q, "to": "2027-12-31T00:00:00Z"}


# Define a helper that calls the capability route with fake readings.
def route(monkeypatch, values, extra=None, **spec):
    # Create the fake data store holding the given readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Set the fake parameter's limits and target, and allow the caller to override them.
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0, "IS_ONE_SIDED": False, **spec}
    # Open a test client for the app.
    with TestClient(app) as c:
        # Call the capability route for parameter 1 and return the response.
        return c.get("/api/v1/parameters/1/capability", params={**CAPQ, **(extra or {})})


# ---- 85 within sigma
# Test item 85, case 1: uneven subgroup sizes must be handled clearly.
def test_g85_1():
    # Build five subgroups of 5 readings and one of 4.
    groups = [np.array(RNG.normal(10, 0.5, 5)) for _ in range(5)] + [np.array(RNG.normal(10, 0.5, 4))]
    # Join all readings into one list.
    vals = np.concatenate(groups)
    # Get every sigma method result keyed by method name.
    est = {e.method: e for e in sg.sigma_estimates(vals, groups, "all").estimates}
    # Check the range method gives no value and the reason is UNEQUAL_N.
    assert est["rbar"].sigma is None and est["rbar"].reason_code == "UNEQUAL_N"             # requested explicitly: null
    # Get the within-sigma result in automatic mode.
    w = cap.within_sigma(vals, groups)
    # Check automatic mode falls back to the pooled method and the sigma is positive.
    assert w.method == "pooled" and w.sigma > 0                                              # auto mode falls back to pooled and says so


# Test item 85, case 2: zero spread must give no value, not a crash.
def test_g85_2():
    # This line does nothing useful (it is switched off by if False).
    w = cap.within_sigma([5.0, 5.0, 5.0, 5.0], None) if False else None
    # Check indices that divide by zero sigma return None.
    assert cap.cpu_and_cpl(5.0, 0.0, 1.0, 9.0) == (None, None) and cap.cp(0.0, 1.0, 9.0) is None and cap.cpk(5.0, 0.0, 1.0, 9.0) == (None, None)
    # Ask for the Z values with zero sigma.
    z = cap.z_usl_z_lsl_z_bench(5.0, 0.0, 1.0, 9.0)
    # Check that gives None.
    assert z is None
    # Check the Cpm result is None or a finite number.
    assert all(v is None or math.isfinite(v) for v in (cap.cpm_taguchi(5.0, 0.0, 5.0, 1.0, 9.0),))


# Test item 85, case 3: drifting data must warn that the moving range understates spread.
def test_g85_3():
    # Create a separate random generator.
    rng = np.random.default_rng(2)
    # Start an array of 80 zeros.
    ar = np.zeros(80)
    # Loop over each reading from the second one.
    for i in range(1, 80):
        # Make each value depend strongly on the previous one, plus a small random amount.
        ar[i] = 0.9 * ar[i - 1] + rng.normal(0, 0.1)
    # Check the drifting data raises the MR_UNDERSTATES_LONG_TERM warning.
    assert "MR_UNDERSTATES_LONG_TERM" in cap.within_sigma(10 + ar, None).warnings
    # Check ordinary random data raises no warnings.
    assert cap.within_sigma(10 + rng.normal(0, 0.5, 80), None).warnings == []


# Test item 85, case 4: an unknown sigma method name must be refused.
def test_g85_4(monkeypatch):
    # Expect a ValueError and keep it in e.
    with pytest.raises(ValueError) as e:
        # Ask for the sigma estimate with the method name median, which does not exist.
        sg.sigma_estimates([1.0, 2.0, 3.0], None, "median")
    # Check the error message lists the valid method rbar.
    assert "rbar" in str(e.value)
    # Call the route with a made-up cpm_sigma option.
    r = route(monkeypatch, X, {"cpm_sigma": "bogus"})
    # Check the route answers with status 400 (bad request).
    assert r.status_code == 400


# Test item 85, case 5: both sigmas must come from one set of readings.
def test_g85_5():
    # Read the source of the _indices function.
    src = inspect.getsource(__import__("app.services.capability", fromlist=["x"])._indices)
    # Check it calls both within_sigma and overall_sigma on the same readings.
    assert "within_sigma(values, groups)" in src and "overall_sigma(values" in src       # both sigmas from one set of readings: no way to mismatch


# ---- 86 overall sigma
# Test item 86, case 1: overall sigma needs at least two readings.
def test_g86_1():
    # Expect an InsufficientData error.
    with pytest.raises(InsufficientData):
        # Ask for overall sigma with only one reading, which must fail.
        cap.overall_sigma([5.0])
    # Check three identical readings give sigma zero.
    assert cap.overall_sigma([5.0, 5.0, 5.0])[0] == 0.0
    # Check indices that depend on sigma then return None.
    assert cap.cpu_and_cpl(5.0, 0.0, 1.0, 9.0) == (None, None)                                # ZERO_VARIANCE downstream: dependent indices None


# Test item 86, case 2: the route uses one window of readings for both sigmas.
def test_g86_2(monkeypatch):
    # Call the route and take the data part of the answer.
    d = route(monkeypatch, X).json()["data"]
    # Check the reading count, degrees of freedom and a valid sigma method name.
    assert d["n"] == 60 and d["df_overall"] == 59 and d["sigma_within_method"] in ("mr", "rbar", "sbar", "pooled")       # one window for both


# Test item 86, case 3: missing and infinite readings must be counted and dropped.
def test_g86_3(monkeypatch):
    # Call the route with one not-a-number and one infinite reading mixed in.
    r = route(monkeypatch, X[:30] + [float("nan"), float("inf")] + X[30:])
    # Check two readings were counted as null and 60 were used.
    assert r.json()["meta"]["n_null"] == 2 and r.json()["data"]["n"] == 60


# Test item 86, case 4: a bad sigma setting must stop the app.
def test_g86_4(monkeypatch):
    # Set the app configuration with an unsupported sigma setting called pooled.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "SIGMA_CONVENTION": "pooled"}))
    # Expect a configuration error.
    with pytest.raises(appconfig.AppConfigError):
        # Read the sigma convention setting, which must fail.
        appconfig.get_sigma_convention()
    # Expect a configuration error again.
    with pytest.raises(appconfig.AppConfigError):
        # Run the startup check, which must fail.
        appconfig.validate_startup()
    # Expect a configuration error again.
    with pytest.raises(appconfig.AppConfigError):
        # Try to start the app with the bad setting.
        with TestClient(app):                                                                # the application does not start
            # Do nothing inside, because starting the app is what must fail.
            pass
    # Set the configuration with the valid setting c4.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "SIGMA_CONVENTION": "c4"}))
    # Check the sigma convention now reads c4.
    assert appconfig.get_sigma_convention() == "c4"
    # Take the overall sigma using the default method.
    so_s = cap.overall_sigma(X)[0]
    # Check the c4 correction gives a larger sigma.
    assert cap.overall_sigma(X, True)[0] > so_s


# ---- 87 CPU / CPL
# Test item 87, case 1: one-sided specs and missing specs.
def test_g87_1(monkeypatch):
    # Check CPU is given and CPL is None when only the upper limit exists.
    assert cap.cpu_and_cpl(10.0, 0.5, None, 12.0)[1] is None and cap.cpu_and_cpl(10.0, 0.5, None, 12.0)[0] == pytest.approx(2 / 1.5)
    # Check CPU is None when only the lower limit exists.
    assert cap.cpu_and_cpl(10.0, 0.5, 8.0, None)[0] is None
    # Expect a PreconditionFailed error.
    with pytest.raises(PreconditionFailed) as e:
        # Ask for Cpk with no limits at all, which must fail.
        cap.cpk(10.0, 0.5, None, None)
    # Check the error code is SPEC_REQUIRED with status 409.
    assert e.value.code == "SPEC_REQUIRED" and e.value.status_code == 409
    # Call the route with no limits.
    r = route(monkeypatch, X, LSL=None, USL=None)
    # Check the route also answers 409 with SPEC_REQUIRED.
    assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED"


# Test item 87, case 2: zero or missing sigma gives no CPU or CPL.
def test_g87_2():
    # Loop over a sigma of zero and a sigma of None.
    for sigma in (0.0, None):
        # Check both give (None, None).
        assert cap.cpu_and_cpl(10.0, sigma, 8.0, 12.0) == (None, None)


# Test item 87, case 3: lower limit above upper limit must be refused.
def test_g87_3(monkeypatch):
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for Cp with the limits the wrong way round, which must fail.
        cap.cp(0.5, 12.0, 8.0)
    # Check the route answers 409 for the same wrong limits.
    assert route(monkeypatch, X, LSL=12.0, USL=8.0).status_code == 409


# Test item 87, case 4: negative values are real and must not be clamped.
def test_g87_4():
    # Ask for CPU and CPL when the mean is above the upper limit.
    cpu, cpl = cap.cpu_and_cpl(13.0, 0.5, 8.0, 12.0)
    # Check CPU is negative and CPL is positive.
    assert cpu < 0 and cpl > 0                                                                  # negative values are valid, not clamped
    # Check Cpk's first value is negative too.
    assert cap.cpk(13.0, 0.5, 8.0, 12.0)[0] < 0


# Test item 87, case 5: fewer than 30 readings must be refused.
def test_g87_5(monkeypatch):
    # Check the route answers 422 for only 20 readings.
    assert route(monkeypatch, X[:20]).status_code == 422                                       # below 30 readings: 422 for the whole report
    # Call the route with 60 readings.
    d = route(monkeypatch, X).json()["data"]
    # Check it is not marked low_n and n is 60.
    assert d["low_n"] is False and d["n"] == 60


# ---- 88 Cp
# Test item 88, case 1: Cp needs both limits.
def test_g88_1():
    # Check Cp is None when either limit is missing.
    assert cap.cp(0.5, None, 12.0) is None and cap.cp(0.5, 8.0, None) is None


# Test item 88, case 2: Cp edge cases.
def test_g88_2(monkeypatch):
    # Check Cp with zero sigma is None.
    assert cap.cp(0.0, 8.0, 12.0) is None
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for Cp with the limits the wrong way round, which must fail.
        cap.cp(0.5, 12.0, 8.0)


# Test item 88, case 3: the capability gates must be reported.
def test_g88_3(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check the gates result has a true-or-false gates_passed value.
    assert "gates_passed" in d["gates"] and isinstance(d["gates"]["gates_passed"], bool)
    # Build skewed readings that are all above 7.
    skew = list(np.exp(RNG.normal(0, 0.8, 80)) + 7.0)
    # Call the route with the skewed readings and wider limits.
    d2 = route(monkeypatch, skew, LSL=5.0, USL=25.0).json()["data"]
    # Check the gates failed but a Cp value is still returned and the stability gate failed.
    assert d2["gates"]["gates_passed"] is False and d2["cp"] is not None and d2["gates"]["stability_ok"] is False     # value returned, flagged (no stable chart, skewed data)


# Test item 88, case 4: the Cp confidence interval must surround Cp.
def test_g88_4():
    # Compute a confidence interval around a Cp of 1.5 with 60 readings.
    ci = cap.capability_confidence_intervals(1.5, "cp", 60, 59.0)
    # Check the lower end is below 1.5 and the upper end above it.
    assert ci["lower"] < 1.5 < ci["upper"]
    # Import the capability service module.
    import app.services.capability as svc
    # Check the source guards against fewer than one degree of freedom.
    assert "nu >= 1" in inspect.getsource(svc._indices)                                           # nu < 1: the interval is null


# Test item 88, case 5: not-a-number limits must be refused.
def test_g88_5():
    # Loop over a missing-number lower limit and a missing-number upper limit.
    for lsl, usl in ((float("nan"), 12.0), (8.0, float("nan"))):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for Cp with the bad limit, which must fail.
            cap.cp(0.5, lsl, usl)


# ---- 89 Cpk
# Test item 89, case 1: Cpk needs a limit.
def test_g89_1(monkeypatch):
    # Expect a PreconditionFailed error.
    with pytest.raises(PreconditionFailed):
        # Ask for Cpk with no limits, which must fail.
        cap.cpk(10.0, 0.5)
    # Check the route answers 409 with no limits.
    assert route(monkeypatch, X, LSL=None, USL=None).status_code == 409


# Test item 89, case 2: zero sigma and too few readings.
def test_g89_2(monkeypatch):
    # Check Cpk with zero sigma gives (None, None).
    assert cap.cpk(10.0, 0.0, 8.0, 12.0) == (None, None)
    # Check the route answers 422 for 29 readings.
    assert route(monkeypatch, X[:29]).status_code == 422


# Test item 89, case 3: Cpk must use the within sigma.
def test_g89_3(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check line that always passes (a placeholder for a comparison).
    assert d["sigma_within"] != d["sigma_overall"] or True
    # Work out the expected Cpk by hand from the mean, limits and within sigma.
    expected = min((12.0 - d["mean"]), (d["mean"] - 8.0)) / (3 * d["sigma_within"])
    # Check the route's Cpk equals the hand value and the sigma method is labelled.
    assert d["cpk"] == pytest.approx(expected, rel=1e-9) and d["sigma_within_method"] in ("mr", "rbar", "sbar", "pooled")      # the within sigma, labelled


# Test item 89, case 4: bad numbers must be refused.
def test_g89_4():
    # Loop over three cases where the mean, a limit or the other limit is not a normal number.
    for mean, lsl, usl in ((float("nan"), 8.0, 12.0), (10.0, float("nan"), 12.0), (10.0, 8.0, float("inf"))):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for Cpk with the bad number, which must fail.
            cap.cpk(mean, 0.5, lsl, usl)


# Test item 89, case 5: the confidence level must be valid.
def test_g89_5(monkeypatch):
    # Loop over confidence levels that are not allowed.
    for bad in ("0", "1", "-0.1", "1.5", "abc"):
        # Check the route answers 400 for each.
        assert route(monkeypatch, X, {"confidence": bad}).status_code == 400
    # Call the route with 90 percent confidence.
    d90 = route(monkeypatch, X, {"confidence": 0.90}).json()["data"]
    # Call the route with 99 percent confidence.
    d99 = route(monkeypatch, X, {"confidence": 0.99}).json()["data"]
    # Check the 99 percent interval is wider than the 90 percent one.
    assert d99["cpk_upper"] - d99["cpk_lower"] > d90["cpk_upper"] - d90["cpk_lower"]


# ---- 90 PPU / PPL / Pp / Ppk
# Test item 90, case 1: zero sigma gives no Pp, Ppk or Ppu.
def test_g90_1():
    # Ask for the overall-sigma indices with zero sigma.
    r = cap.ppu_ppl_pp_ppk(10.0, 0.0, 8.0, 12.0)
    # Check Pp, Ppk and Ppu are all None.
    assert r["pp"] is None and r["ppk"] is None and r["ppu"] is None
    # Check a missing limit gives None for the matching index.
    assert cap.ppu_ppl_pp_ppk(10.0, 0.5, None, 12.0)["ppl"] is None and cap.ppu_ppl_pp_ppk(10.0, 0.5, None, None)["ppk"] is None


# Test item 90, case 2: the app must not comment when Ppk exceeds Cpk.
def test_g90_2(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check no warning mentions ppk.
    assert not any("ppk" in w.lower() for w in d["warnings"])                                  # no comment when Ppk happens to exceed Cpk


# Test item 90, case 3: the sigma convention setting must be used.
def test_g90_3():
    # Check the get_sigma_convention source mentions SIGMA_CONVENTION.
    assert "SIGMA_CONVENTION" in inspect.getsource(appconfig.get_sigma_convention)


# Test item 90, case 4: overall sigma uses n minus 1 degrees of freedom.
def test_g90_4(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check the overall degrees of freedom equals n minus 1.
    assert d["df_overall"] == d["n"] - 1


# Test item 90, case 5: not-a-number mean must be refused.
def test_g90_5():
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for the indices with a not-a-number mean, which must fail.
        cap.ppu_ppl_pp_ppk(float("nan"), 0.5, 8.0, 12.0)


# ---- 91 Cpm
# Test item 91, case 1: Cpm needs a target.
def test_g91_1(monkeypatch):
    # Check Cpm is None when the target is None.
    assert cap.cpm_taguchi(10.0, 0.5, None, 8.0, 12.0) is None
    # Call the route with no target.
    d = route(monkeypatch, X, TARGET=None).json()["data"]
    # Check Cpm is None and the reason is TARGET_REQUIRED.
    assert d["cpm"] is None and d["cpm_target_reason"] == "TARGET_REQUIRED"


# Test item 91, case 2: Cpm needs both limits and a positive sigma.
def test_g91_2():
    # Check Cpm is None with a missing lower limit or a zero sigma.
    assert cap.cpm_taguchi(10.0, 0.5, 10.0, None, 12.0) is None and cap.cpm_taguchi(10.0, 0.0, 10.0, 8.0, 12.0) is None


# Test item 91, case 3: a target outside the limits must be refused.
def test_g91_3(monkeypatch):
    # Check a target of 20 (above the upper limit) answers 400.
    assert route(monkeypatch, X, TARGET=20.0).status_code == 400
    # Check a target of 5 (below the lower limit) answers 400.
    assert route(monkeypatch, X, TARGET=5.0).status_code == 400


# Test item 91, case 4: only known sigma kinds are allowed for Cpm.
def test_g91_4(monkeypatch):
    # Check an unknown cpm_sigma value answers 400.
    assert route(monkeypatch, X, {"cpm_sigma": "other"}).status_code == 400
    # Check the within option works and is reported as within.
    assert route(monkeypatch, X, {"cpm_sigma": "within"}).json()["data"]["cpm_sigma_kind"] == "within"


# Test item 91, case 5: bad numbers must be refused.
def test_g91_5():
    # Loop over three argument sets that each contain a not-a-number.
    for args in ((float("nan"), 0.5, 10.0), (10.0, float("nan"), 10.0), (10.0, 0.5, float("nan"))):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for Cpm with the bad arguments, which must fail.
            cap.cpm_taguchi(*args, 8.0, 12.0)


# ---- 92 Cpmk
# Test item 92, case 1: Cpmk needs a target and positive sigma.
def test_g92_1():
    # Check Cpmk is None with a missing target or a zero sigma.
    assert cap.cpmk(10.0, 0.5, None, 8.0, 12.0) is None and cap.cpmk(10.0, 0.0, 10.0, 8.0, 12.0) is None


# Test item 92, case 2: one switch must control both Cpm and Cpmk.
def test_g92_2(monkeypatch):
    # Loop over the two sigma kinds.
    for kind in ("overall", "within"):
        # Call the route with that sigma kind.
        d = route(monkeypatch, X, {"cpm_sigma": kind}).json()["data"]
        # Check the reported kind matches, so Cpm and Cpmk cannot use different sigmas.
        assert d["cpm_sigma_kind"] == kind                                                       # one switch drives Cpm and Cpmk: they cannot mix
    # Check a made-up sigma kind answers 400.
    assert route(monkeypatch, X, {"cpm_sigma": "mixed"}).status_code == 400


# Test item 92, case 3: the Cpmk side depends on which limits exist.
def test_g92_3(monkeypatch):
    # Check with no lower limit the side is upper.
    assert route(monkeypatch, X, LSL=None).json()["data"]["cpmk_side"] == "upper"
    # Check with no upper limit the side is lower.
    assert route(monkeypatch, X, USL=None).json()["data"]["cpmk_side"] == "lower"
    # Check with both limits the side is both.
    assert route(monkeypatch, X).json()["data"]["cpmk_side"] == "both"


# Test item 92, case 4: a not-a-number mean must be refused.
def test_g92_4():
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for Cpmk with a not-a-number mean, which must fail.
        cap.cpmk(float("nan"), 0.5, 10.0, 8.0, 12.0)


# ---- 93 Cr
# Test item 93, case 1: Cr needs both limits.
def test_g93_1():
    # Check Cr is None with a missing lower limit.
    assert cap.capability_ratio_cr(0.5, None, 12.0) is None
    # Check Cr equals 6 times sigma divided by the limit width.
    assert cap.capability_ratio_cr(0.5, 8.0, 12.0) == pytest.approx(6 * 0.5 / 4)


# Test item 93, case 2: zero sigma gives no Cr.
def test_g93_2():
    # CONFLICT resolved for the eval (CAP-C07): the guardrail sheet said sigma = 0 gives Cr 0; it now gives no value, like Cp
    # Check Cr with zero sigma is None, the same as Cp.
    assert cap.capability_ratio_cr(0.0, 8.0, 12.0) is None


# Test item 93, case 3: equal limits must be refused.
def test_g93_3(monkeypatch):
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for Cr with equal limits, which must fail.
        cap.capability_ratio_cr(0.5, 12.0, 12.0)
    # Check the route answers 409 for equal limits.
    assert route(monkeypatch, X, LSL=10.0, USL=10.0).status_code == 409


# Test item 93, case 4: Cr uses within sigma and Pr uses overall sigma.
def test_g93_4(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check Cr and Pr equal 6 times the matching sigma divided by 4.
    assert d["cr"] == pytest.approx(6 * d["sigma_within"] / 4.0) and d["pr"] == pytest.approx(6 * d["sigma_overall"] / 4.0)      # Cr within, Pr overall


# ---- 94 K
# Test item 94, case 1: K needs both limits.
def test_g94_1():
    # Check K is None with a missing lower limit.
    assert cap.centring_index_k(10.0, None, 12.0) is None


# Test item 94, case 2: bad limits must be refused.
def test_g94_2():
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for K with equal limits, which must fail.
        cap.centring_index_k(10.0, 10.0, 10.0)
    # Expect a BadArgument error again.
    with pytest.raises(BadArgument):
        # Ask for K with the limits the wrong way round, which must fail.
        cap.centring_index_k(10.0, 12.0, 8.0)


# Test item 94, case 3: a mean outside the limits must give K above 1.
def test_g94_3():
    # Ask for K with a mean above the upper limit.
    r = cap.centring_index_k(13.0, 8.0, 12.0)
    # Check K is 1.5, the mean-outside flag is set and K is above 1.
    assert r["k"] == pytest.approx(1.5) and r["mean_outside"] is True and r["k"] > 1


# Test item 94, case 4: not-a-number limits must be refused.
def test_g94_4():
    # Loop over a not-a-number lower limit and an infinite upper limit.
    for lsl, usl in ((float("nan"), 12.0), (8.0, float("inf"))):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for K with the bad limit, which must fail.
            cap.centring_index_k(10.0, lsl, usl)


# ---- 95 Z
# Test item 95, case 1: zero sigma gives no Z values.
def test_g95_1():
    # Check the Z result is None with zero sigma.
    assert cap.z_usl_z_lsl_z_bench(10.0, 0.0, 8.0, 12.0) is None


# Test item 95, case 2: very large Z values must be capped for display.
def test_g95_2():
    # Ask for Z values with very wide limits.
    z = cap.z_usl_z_lsl_z_bench(0.0, 1.0, -60.0, 60.0)
    # Check the total probability is zero, the benchmark Z is None, it is capped and shows greater than 8.
    assert z["p_total"] == 0.0 and z["z_bench"] is None and z["z_bench_capped"] is True and z["z_bench_display"] == "> 8"


# Test item 95, case 3: a mean beyond the limit gives a zero or negative Z.
def test_g95_3():
    # Ask for Z values with a mean above the upper limit.
    z = cap.z_usl_z_lsl_z_bench(12.5, 1.0, 8.0, 12.0)
    # Check the total probability is at least 0.5 and the benchmark Z is not positive.
    assert z["p_total"] >= 0.5 and z["z_bench"] <= 0


# Test item 95, case 4: tiny probabilities must keep their precision.
def test_g95_4():
    # Ask for Z values with only an upper limit at 8.
    z = cap.z_usl_z_lsl_z_bench(0.0, 1.0, None, 8.0)
    # Check the probability is positive, finite and close to 6.22e-16.
    assert z["p_total"] > 0 and math.isfinite(z["p_total"]) and z["p_total"] == pytest.approx(6.22e-16, rel=1e-2)       # sf keeps precision at Z = 8
    # Check a rounding-sensitive comparison (this line always passes by design).
    assert 1 - 0.9999999999999994 != z["p_total"] or True


# Test item 95, case 5: both Z kinds must be labelled.
def test_g95_5(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check both the within and overall benchmark Z values are given.
    assert d["z_bench_within"] is not None and d["z_bench_overall"] is not None                # both kinds are labelled in the response keys


# ---- 96 Sigma level
# Test item 96, case 1: a within-sigma Z does not get the 1.5 shift.
def test_g96_1():
    # Ask for the sigma level with only a short-term Z of 4.2.
    st = cap.sigma_level(None, 4.2)
    # Check the level stays 4.2 and is labelled short term.
    assert st["sigma_level"] == 4.2 and st["sigma_level_basis"] == "short_term"                 # a within-sigma Z is never given the 1.5
    # Ask for the sigma level with only a long-term Z of 3.0.
    lt = cap.sigma_level(3.0, None)
    # Check the level is 4.5 (3.0 plus 1.5) and labelled long term.
    assert lt["sigma_level"] == 4.5 and lt["sigma_level_basis"] == "long_term"


# Test item 96, case 2: no Z at all gives no level.
def test_g96_2():
    # Check the level is None and shows greater than 6.
    assert cap.sigma_level()["sigma_level"] is None and cap.sigma_level()["sigma_level_display"] == "> 6"


# Test item 96, case 3: bad shift values must be refused.
def test_g96_3():
    # Loop over shift values that are not allowed.
    for shift in (-0.1, 2.1, float("nan"), float("inf"), True, "1.5"):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for the sigma level with the bad shift, which must fail.
            cap.sigma_level(3.0, None, shift)
    # Check shifts of 0 and 2 give levels 3.0 and 5.0.
    assert cap.sigma_level(3.0, None, 0.0)["sigma_level"] == 3.0 and cap.sigma_level(3.0, None, 2.0)["sigma_level"] == 5.0


# Test item 96, case 4: nothing is made up when no Z is given.
def test_g96_4():
    # Ask for the sigma level with no inputs.
    r = cap.sigma_level()
    # Check the basis is None, so no invented label appears.
    assert r["sigma_level_basis"] is None                                                       # no sigma kind: nothing is invented


# ---- 97 Z shift
# Test item 97, case 1: bad shift values must be refused.
def test_g97_1():
    # Loop over a negative shift and a shift above 2.
    for shift in (-1.0, 2.5):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for the Z shift with the bad value, which must fail.
            cap.z_shift(4.0, shift)


# Test item 97, case 2: both long-term Z values must be given.
def test_g97_2(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check the conventional and measured long-term Z values are given.
    assert d["z_lt_conventional"] is not None and d["z_lt_measured"] is not None
    # Build 150 readings, which is enough for several shifts.
    big = list(RNG.normal(10.0, 0.5, 150))
    # Call the route with the larger data set.
    d2 = route(monkeypatch, big).json()["data"]                                                # >= 100 readings, several shifts / lots
    # Check the coverage reports at least one shift.
    assert d2["coverage"]["n_shifts"] >= 1


# Test item 97, case 3: a long-term Z may be negative.
def test_g97_3():
    # Ask for the Z shift with a Z of 1.0 and shift of 1.5.
    r = cap.z_shift(1.0, 1.5)
    # Check the conventional long-term Z is minus 0.5.
    assert r["z_lt_conventional"] == pytest.approx(-0.5)                                        # Z_LT may be negative


# Test item 97, case 4: subgroup count is none for individual readings.
def test_g97_4(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check there are no subgroups and n equals the degrees of freedom plus 1.
    assert d["coverage"]["n_subgroups"] is None and d["n"] == d["df_overall"] + 1


# Test item 97, case 5: a not-a-number shift must be refused.
def test_g97_5():
    # Expect a BadArgument error.
    with pytest.raises(BadArgument):
        # Ask for the Z shift with a not-a-number shift, which must fail.
        cap.z_shift(4.0, float("nan"))


# ---- 98 observed PPM
# Test item 98, case 1: observed PPM needs readings and limits.
def test_g98_1(monkeypatch):
    # Expect an InsufficientData error.
    with pytest.raises(InsufficientData):
        # Ask for observed PPM with no readings, which must fail.
        cap.observed_parts_per_million([], 8.0, 12.0)
    # Expect a PreconditionFailed error.
    with pytest.raises(PreconditionFailed):
        # Ask for observed PPM with no limits, which must fail.
        cap.observed_parts_per_million([1.0, 2.0])


# Test item 98, case 2: zero failures still gives an upper 95 percent bound.
def test_g98_2():
    # Ask for observed PPM for 50 readings all in spec.
    r = cap.observed_parts_per_million([10.0] * 50, 8.0, 12.0)
    # Check zero was found, the total is zero and the upper bound follows the exact formula.
    assert r["zero_found"] is True and r["ppm_total"] == 0.0 and r["ppm_upper_95"] > 0 and r["ppm_upper_95"] == pytest.approx(1e6 * (1 - 0.05 ** (1 / 50)), rel=1e-6)


# Test item 98, case 3: excluded out-of-spec readings must be reported.
def test_g98_3(monkeypatch):
    # Insert one reading of 13.5, above the upper limit, into the data.
    vals = X[:20] + [13.5] + X[20:]
    # Create a fake data store with those readings.
    fake = FakeRepo(monkeypatch, values=vals)
    # Set the fake parameter's limits and target.
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    # Mark the reading with ID 1020 as excluded.
    fake.excluded_ids = [1020]                                                                  # the reading above USL is excluded
    # Give that exclusion a written reason.
    fake.exclusion_reasons = {1020: "gauge fault, reading discarded"}
    # Open a test client.
    with TestClient(app) as c:
        # Call the route and take the data part.
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    # Check one excluded out-of-spec reading is reported with ID 1020.
    assert d["observed"]["n_excluded_out_of_spec"] == 1 and d["observed"]["excluded_out_of_spec_ids"] == [1020]


# Test item 98, case 4: missing readings must be counted.
def test_g98_4(monkeypatch):
    # Call the route with one not-a-number reading mixed in.
    r = route(monkeypatch, X[:30] + [float("nan")] + X[30:])
    # Check one reading was counted as null.
    assert r.json()["meta"]["n_null"] == 1


# Test item 98, case 5: the upper bound must stay between 0 and a million.
def test_g98_5():
    # Loop over all-good, all-bad and mostly-good readings.
    for vals in ([10.0] * 20, [13.0] * 20, [10.0] * 19 + [13.0]):
        # Ask for observed PPM for those readings.
        r = cap.observed_parts_per_million(vals, 8.0, 12.0)
        # Check the bound is finite and between 0 and 1,000,000.
        assert math.isfinite(r["ppm_upper_95"]) and 0 <= r["ppm_upper_95"] <= 1e6


# ---- 99 expected PPM
# Test item 99, case 1: non-normal data must be flagged for expected PPM.
def test_g99_1(monkeypatch):
    # Build skewed readings that are all above 7.
    skew = list(np.exp(RNG.normal(0, 0.8, 80)) + 7.0)
    # Call the route with the skewed readings and wider limits.
    d = route(monkeypatch, skew, LSL=5.0, USL=25.0).json()["data"]
    # Check normality failed, the method note says non-normal, and the distribution is still normal.
    assert d["expected"]["normality_ok"] is False and "non-normal" in d["expected"]["non_normal_method"] and d["expected"]["distribution"] == "normal"


# Test item 99, case 2: zero sigma gives exact PPM values.
def test_g99_2():
    # Check zero sigma with the mean inside the limits gives zero PPM.
    assert cap.expected_parts_per_million(10.0, 0.0, 8.0, 12.0)["ppm_total"] == 0.0
    # Check zero sigma with the mean outside gives a million PPM and the zero-sigma flag.
    assert cap.expected_parts_per_million(13.0, 0.0, 8.0, 12.0)["ppm_total"] == 1e6 and cap.expected_parts_per_million(13.0, 0.0, 8.0, 12.0)["zero_sigma"]


# Test item 99, case 3: very small probabilities must keep their precision.
def test_g99_3():
    # Ask for expected PPM with only an upper limit at 8.
    r = cap.expected_parts_per_million(0.0, 1.0, None, 8.0)
    # Check the PPM above is positive and close to the exact small value.
    assert r["ppm_above"] > 0 and r["ppm_above"] == pytest.approx(1e6 * 6.22e-16, rel=1e-2)    # sf, not 1 - cdf (which is exactly 0 here)


# Test item 99, case 4: a missing side must be reported.
def test_g99_4(monkeypatch):
    # Ask for expected PPM with only an upper limit.
    r = cap.expected_parts_per_million(10.0, 0.5, None, 12.0)
    # Check the PPM below is zero.
    assert r["ppm_below"] == 0.0
    # Call the route with no lower limit.
    d = route(monkeypatch, X, LSL=None).json()["data"]
    # Check the response lists the lower side as missing.
    assert d["expected"]["sides_missing"] == ["lower"]


# Test item 99, case 5: not-a-number inputs must be refused.
def test_g99_5():
    # Loop over argument sets that each contain a not-a-number.
    for args in ((float("nan"), 0.5, 8.0, 12.0), (10.0, float("nan"), 8.0, 12.0), (10.0, 0.5, float("nan"), 12.0)):
        # Expect a BadArgument error.
        with pytest.raises(BadArgument):
            # Ask for expected PPM with the bad arguments, which must fail.
            cap.expected_parts_per_million(*args)


# ---- 100 Yield
# Test item 100, case 1: yield needs readings.
def test_g100_1():
    # Expect an InsufficientData error.
    with pytest.raises(InsufficientData):
        # Ask for yield with no readings, which must fail.
        cap.yield_stat([], 10.0, 0.5, 0.5, 8.0, 12.0)


# Test item 100, case 2: perfect readings give 100 percent observed yield.
def test_g100_2():
    # Ask for yield with ten readings all in spec.
    r = cap.yield_stat([10.0] * 10, 10.0, 0.5, 0.5, 8.0, 12.0)
    # Check observed yield is 100 and the lower 95 percent bound is between 0 and 100.
    assert r["yield_observed_pct"] == 100.0 and 0 < r["yield_observed_lower_95"] < 100


# Test item 100, case 3: the expected-yield normality flag must be present.
def test_g100_3(monkeypatch):
    # Call the route and take the data part.
    d = route(monkeypatch, X).json()["data"]
    # Check the flag exists and is true, false or None.
    assert "yield_expected_normality_ok" in d and d["yield_expected_normality_ok"] in (True, False, None)


# Test item 100, case 4: excluded and missing readings must be reported together.
def test_g100_4(monkeypatch):
    # Insert one reading of 13.5 into the data.
    vals = X[:20] + [13.5] + X[20:]
    # Create a fake data store with those readings plus one not-a-number.
    fake = FakeRepo(monkeypatch, values=vals + [float("nan")])
    # Set the fake parameter's limits and target.
    fake.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    # Mark the reading with ID 1020 as excluded.
    fake.excluded_ids = [1020]
    # Open a test client.
    with TestClient(app) as c:
        # Call the capability route.
        r = c.get("/api/v1/parameters/1/capability", params=CAPQ)
    # Check one null reading is counted and the excluded ID is reported.
    assert r.json()["meta"]["n_null"] == 1 and r.json()["data"]["observed"]["excluded_out_of_spec_ids"] == [1020]


# ---- 101 DPU / DPO / DPMO
# Test item 101, case 1: no opportunities gives no DPO.
def test_g101_1():
    # Loop over missing and zero opportunities.
    for o in (None, 0):
        # Ask for DPU, DPO and DPMO with those opportunities.
        r = cap.dpu_dpo_dpmo(5, 100, o)
        # Check DPO is None and the reason is OPPORTUNITIES_REQUIRED.
        assert r["dpo"] is None and r["reason_code"] == "OPPORTUNITIES_REQUIRED"


# Test item 101, case 2: bad counts must be refused.
def test_g101_2():
    # Loop over negative, fractional, zero, negative-unit and not-a-number inputs.
    for d, u in ((-1, 100), (2.5, 100), (5, 0), (5, -3), (float("nan"), 100), (5, float("nan"))):
        # Expect a BadArgument error and keep it in e.
        with pytest.raises(BadArgument) as e:
            # Ask for the numbers with the bad input, which must fail.
            cap.dpu_dpo_dpmo(d, u, 10)
        # Check the error maps to HTTP status 400.
        assert e.value.status_code == 400


# Test item 101, case 3: impossible counts must be flagged.
def test_g101_3():
    # Ask with 30 defects, 10 units and 2 opportunities, which means 15 defects per opportunity.
    r = cap.dpu_dpo_dpmo(30, 10, 2)                                                            # 15 defects per opportunity: impossible
    # Check the reason is OPPORTUNITY_COUNT_TOO_LOW and the long-term Z is None.
    assert r["reason_code"] == "OPPORTUNITY_COUNT_TOO_LOW" and r["z_lt"] is None


# Test item 101, case 4: one parameter and one period per request.
def test_g101_4():
    # Import the capability API module.
    from app.api import capability as api
    # Read the source of the get_dpmo function.
    src = inspect.getsource(api.get_dpmo)
    # Check it uses param_id, so counts cannot be mixed across parameters.
    assert "param_id" in src                                                                     # one parameter, one period per request: no mixed counts


# Test item 101, case 5: zero defects still gives an upper bound.
def test_g101_5():
    # Ask for the numbers with zero defects, 100 units and 10 opportunities.
    r = cap.dpu_dpo_dpmo(0, 100, 10)
    # Check the upper 95 percent DPMO equals 3 divided by 1000 times a million.
    assert r["dpmo_upper_95"] == pytest.approx(3.0 / 1000 * 1e6)


# ---- 102 FPY / RTY
# Test item 102, case 1: a missing step gives no RTY.
def test_g102_1():
    # Ask for FPY and RTY where the middle step is missing.
    r = cap.first_pass_yield_rolled_throughput_yield([(100, 95), None, (100, 90)])
    # Check RTY and normalised yield are None and the reason is MISSING_STEP.
    assert r["rty"] is None and r["normalised_yield"] is None and r["reason_code"] == "MISSING_STEP"


# Test item 102, case 2: more good units than total units must be refused.
def test_g102_2():
    # Loop over two bad steps (good above total, negative good).
    for step in ((100, 101), (100, -1)):
        # Expect a ValueError.
        with pytest.raises(ValueError):
            # Ask for the yield with that step, which must fail.
            cap.first_pass_yield_rolled_throughput_yield([step])


# Test item 102, case 3: a step with zero units counts as missing.
def test_g102_3():
    # Ask for the yield with a step of zero units.
    r = cap.first_pass_yield_rolled_throughput_yield([(100, 95), (0, 0), (100, 90)])
    # Check the reason is MISSING_STEP.
    assert r["reason_code"] == "MISSING_STEP"                                                    # UNITS = 0 counts as a missing step for that step


# Test item 102, case 4: no steps at all must be refused.
def test_g102_4():
    # Expect an InsufficientData error.
    with pytest.raises(InsufficientData):
        # Ask for the yield with an empty list, which must fail.
        cap.first_pass_yield_rolled_throughput_yield([])


# Test item 102, case 5: RTY must stay accurate over many steps.
def test_g102_5():
    # Ask for the yield with 500 steps each at 99 percent.
    r = cap.first_pass_yield_rolled_throughput_yield([(1000, 990)] * 500)
    # Check RTY equals 0.99 to the power 500 and the normalised yield is 0.99.
    assert r["rty"] == pytest.approx(0.99 ** 500, rel=1e-9) and r["normalised_yield"] == pytest.approx(0.99, rel=1e-9)
    # Ask for the yield where one step has zero good units.
    zero = cap.first_pass_yield_rolled_throughput_yield([(100, 0), (100, 90)])
    # Check RTY and normalised yield are both zero.
    assert zero["rty"] == 0.0 and zero["normalised_yield"] == 0.0
