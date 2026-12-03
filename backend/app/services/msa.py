import numpy as np
import pandas as pd

from app import appconfig
from app.db import repo
from app.errors import InsufficientData, InvalidInput, NotFound, ParameterNotFound, PreconditionFailed
from app.spc.prepare import PrepareCounts
from app.services.capability import _num
from app.services.charts import Outcome
from app.spc import msa


class StudyNotFound(NotFound):
    code = "MSA_STUDY_NOT_FOUND"

    def __init__(self, study_id) -> None:
        super().__init__(f"No MSA study with STUDY_ID {study_id!r}")


async def _study(study_id: int):
    r = await repo.fetch_msa_study(study_id)
    if r.study is None:
        raise StudyNotFound(study_id)
    spec = {"lsl": None, "usl": None, "target": None}
    row = (await repo.fetch_parameter(r.study["PARAM_ID"])).row if r.study.get("PARAM_ID") is not None else None
    if row is not None:
        spec = {"lsl": _num(row.get("LSL")), "usl": _num(row.get("USL")), "target": _num(row.get("TARGET"))}
    return r.study, r.readings, spec, r.query_id


def _finite(df: pd.DataFrame, col: str):
    """Rows whose `col` is NULL, NaN or Inf are dropped and counted before anything is calculated."""
    v = pd.to_numeric(df[col], errors="coerce")
    ok = np.isfinite(v.to_numpy(dtype="float64", na_value=np.nan))
    return df[ok], int((~ok).sum())


def _counts(total: int, dropped: int) -> PrepareCounts:
    return PrepareCounts(total, 0, dropped, total - dropped, 0, 0)


def _cube(readings: pd.DataFrame, col="VALUE"):
    """parts x operators x trials array from the long readings; any missing cell -> 422 UNBALANCED_STUDY listing it."""
    df, _ = _finite(readings, col)
    if df.empty:
        raise InsufficientData(0, 1, "the study has no readings")
    parts, ops, trials = sorted(df["PART_NO"].unique()), sorted(df["OPERATOR_ID"].unique()), sorted(df["TRIAL_NO"].unique())
    idx = {(p, o, t): v for p, o, t, v in zip(df["PART_NO"], df["OPERATOR_ID"], df["TRIAL_NO"], df[col])}
    missing = [{"part_no": int(p), "operator_id": str(o), "trial_no": int(t)} for p in parts for o in ops for t in trials if (p, o, t) not in idx]
    if missing or len(df) != len(idx):
        raise msa.UnbalancedStudy(missing)
    return np.array([[[idx[(p, o, t)] for t in trials] for o in ops] for p in parts], dtype="float64"), parts, ops, trials


async def grr(study_id, method, pool_p, historical_sigma) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    cube, *_ = _cube(rd)
    n_bad = _finite(rd, "VALUE")[1]
    mult = appconfig.get_grr_spread_multiplier()
    try:
        if method == "anova":
            r = msa.gauge_r_r_anova_method(cube, spec["lsl"], spec["usl"], pool_p, mult, historical_sigma)
        else:
            r = msa.gauge_r_r_average_and_range_method(cube, spec["lsl"], spec["usl"], mult)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome(r, q, _counts(len(rd), n_bad))


def _single_operator(rd: pd.DataFrame):
    d, n_bad = _finite(rd, "VALUE")
    vals = d["VALUE"].to_numpy(dtype="float64")
    if len(vals) == 0:
        raise InsufficientData(0, 2)
    ref = d["REFERENCE_VALUE"].dropna().unique()
    return vals, ref, _counts(len(rd), n_bad)


async def bias(study_id, reference, reference_uncertainty=None) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    vals, ref, cnt = _single_operator(rd)
    if reference is None:
        if len(ref) != 1:
            raise InvalidInput("give the reference value (the study carries none or several)")
        reference = float(ref[0])
    tol = None if spec["lsl"] is None or spec["usl"] is None else spec["usl"] - spec["lsl"]
    try:
        return Outcome(msa.bias(vals, reference, tol, reference_uncertainty=reference_uncertainty), q, cnt)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def linearity(study_id, process_variation) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d, n_bad = _finite(rd, "VALUE")
    if d.empty:
        raise InsufficientData(0, 1, "linearity needs readings with a reference value")
    if d["REFERENCE_VALUE"].isna().any() or not np.all(np.isfinite(d["REFERENCE_VALUE"].to_numpy(dtype="float64", na_value=np.nan))):
        raise InvalidInput("every reading needs a finite reference value: linearity cannot be computed without them")
    try:
        return Outcome(msa.linearity(d["REFERENCE_VALUE"].to_numpy(dtype="float64"), d["VALUE"].to_numpy(dtype="float64"), process_variation), q, _counts(len(rd), n_bad))
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def type1(study_id, k_pct, l_sigma, resolution, reference, allow_other_l=False) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    if spec["lsl"] is None or spec["usl"] is None:
        raise PreconditionFailed("TOLERANCE_REQUIRED", "A Type 1 study needs a two-sided tolerance (LSL and USL)")
    vals, ref, cnt = _single_operator(rd)
    if reference is None:
        if len(ref) != 1:
            raise InvalidInput("give the reference value (the study carries none or several)")
        reference = float(ref[0])
    try:
        return Outcome(msa.type_1_gauge_study(vals, reference, spec["usl"] - spec["lsl"], k_pct, l_sigma, resolution, allow_other_l=allow_other_l), q, cnt)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def agreement(study_id, good, weights=None) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d, n_bad = _finite(rd, "RATING")
    if d.empty:
        raise InsufficientData(0, 1, "the study has no ratings")
    cube, parts, ops, trials = _cube(d, "RATING")
    ratings = {str(o): cube[:, i, :] for i, o in enumerate(ops)}
    std = None
    ref = d.groupby("PART_NO")["REFERENCE_VALUE"].first()
    if ref.notna().all():
        std = ref.loc[parts].to_numpy()
    try:
        return Outcome(msa.attribute_agreement_kappa(ratings, std, good, weights), q, _counts(len(rd), n_bad))
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def stability(study_id) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d, n_bad = _finite(rd, "VALUE")
    d = d.sort_values(["PART_NO", "TRIAL_NO"], kind="stable")
    ref = d["REFERENCE_VALUE"].dropna().unique()
    if len(ref) > 1:
        raise InvalidInput(f"the readings belong to {len(ref)} different masters (reference values {sorted(float(r) for r in ref)[:5]}): one study, one master")
    try:
        return Outcome(msa.gauge_stability(d["VALUE"].to_numpy(dtype="float64"), float(ref[0]) if len(ref) == 1 else None), q, _counts(len(rd), n_bad))
    except ValueError as e:
        raise InvalidInput(str(e)) from None


_STAB_ACTIONS = ("GAUGE_STABILITY_FROZEN", "GAUGE_MASTER_REPLACED")


async def _stability_period_state(study_id: int) -> str | None:
    """The latest gauge-stability event of the study (audit entries; the newest decides): 'GAUGE_STABILITY_FROZEN', 'GAUGE_MASTER_REPLACED' or None."""
    best = None
    for act in _STAB_ACTIONS:
        fr = (await repo.fetch_audit_by_action(act)).frame
        for _, r in fr.iterrows():
            if str(r["ENTITY_TYPE"]) == "MSA_STUDY" and str(r["ENTITY_ID"]) == str(study_id):
                at = pd.Timestamp(r["EVENT_AT"])
                if best is None or at > best[0]:
                    best = (at, act)
    return None if best is None else best[1]


async def stability_freeze_check(study_id: int) -> Outcome:
    """Gate for freezing the gauge-stability limits: a baseline of at least 20 readings without a significant trend (409 BASELINE_NOT_STABLE), and no frozen limits
    already open in the current master period (409 LIMITS_ALREADY_FROZEN; a master-replaced event opens a new period)."""
    out = await stability(study_id)
    d = out.data
    if not d["can_freeze"]:
        why = "fewer than 20 readings (trial limits)" if d["limits"]["is_trial"] else "the baseline has a significant trend"
        raise PreconditionFailed("BASELINE_NOT_STABLE", f"The gauge-stability limits cannot be frozen: {why}", status=d["status"], mann_kendall_p=d["drift"]["mann_kendall_p"], is_trial=d["limits"]["is_trial"])
    if await _stability_period_state(study_id) == "GAUGE_STABILITY_FROZEN":
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "Gauge-stability limits are already frozen for the current master: record a master-replaced event to open a new period")
    return out


async def master_replaced_check(study_id: int) -> str:
    study, _rd, _spec, q = await _study(study_id)
    return q


def uncertainty(req) -> Outcome:
    try:
        return Outcome(msa.measurement_uncertainty([s.model_dump() for s in req.sources], req.tolerance, req.coverage_factor), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


import re as _re
from datetime import date as _date

STUDY_TYPES = ("GRR", "BIAS", "LINEARITY", "TYPE1", "ATTRIBUTE", "STABILITY")
LABEL_RE = _re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,49}$")
MAX_STUDY_READINGS = 5000


async def check_study(req) -> tuple[int, int, int]:
    """The checks of a study before it is used. Returns the numbers of parts, operators and trials."""
    if (await repo.fetch_parameter(req.param_id)).row is None:
        raise ParameterNotFound(req.param_id)
    if req.study_type not in STUDY_TYPES:
        raise InvalidInput(f"study_type must be one of {list(STUDY_TYPES)}")
    if req.study_date is not None and req.study_date > _date.today():
        raise InvalidInput("the study date is in the future")
    if not req.readings or len(req.readings) > MAX_STUDY_READINGS:
        raise InvalidInput(f"a study holds 1 to {MAX_STUDY_READINGS} readings")
    seen = set()
    for r in req.readings:
        if not LABEL_RE.match(r.operator_id):
            raise InvalidInput(f"operator_id {r.operator_id[:30]!r} is not a valid label (letters, digits, space, _ . - ; at most 50 characters)")
        key = (r.part_no, r.operator_id, r.trial_no)
        if key in seen:
            raise InvalidInput(f"duplicate cell: part {r.part_no}, operator {r.operator_id}, trial {r.trial_no}")
        seen.add(key)
    return len({k[0] for k in seen}), len({k[1] for k in seen}), len({k[2] for k in seen})


async def create_study(req, user: str) -> Outcome:
    """Store a study (MSA_STUDY) and its readings (FACT_MSA_READING) with bound parameters. Operator labels are validated identifiers (letters, digits,
    space, '_', '.', '-'; at most 50); part and trial numbers are positive; a duplicate (part, operator, trial) cell is refused."""
    n_parts, n_ops, n_trials = await check_study(req)
    res = await repo.insert_msa_study(req.param_id, req.study_type, req.study_date, n_parts, n_ops, n_trials,
                                      [(r.part_no, r.operator_id, r.trial_no, r.value, r.rating, r.reference_value) for r in req.readings])
    return Outcome({"study_id": int(res.row["STUDY_ID"]), "param_id": req.param_id, "study_type": req.study_type, "n_parts": n_parts,
                    "n_operators": n_ops, "n_trials": n_trials, "n_readings": len(req.readings), "created_by": user}, res.query_id)
