import numpy as np
import pandas as pd

from app import appconfig
from app.db import repo
from app.errors import InsufficientData, InvalidInput, NotFound, ParameterNotFound, PreconditionFailed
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


def _cube(readings: pd.DataFrame, col="VALUE"):
    """parts x operators x trials array from the long readings; any missing cell -> 422 UNBALANCED_STUDY listing it."""
    df = readings.dropna(subset=[col])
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
    mult = appconfig.get_grr_spread_multiplier()
    try:
        if method == "anova":
            r = msa.gauge_r_r_anova_method(cube, spec["lsl"], spec["usl"], pool_p, mult, historical_sigma)
        else:
            r = msa.gauge_r_r_average_and_range_method(cube, spec["lsl"], spec["usl"], mult)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome(r, q)


def _single_operator(rd: pd.DataFrame):
    vals = rd["VALUE"].dropna().to_numpy(dtype="float64")
    if len(vals) == 0:
        raise InsufficientData(0, 2)
    ref = rd["REFERENCE_VALUE"].dropna().unique()
    return vals, ref


async def bias(study_id, reference) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    vals, ref = _single_operator(rd)
    if reference is None:
        if len(ref) != 1:
            raise InvalidInput("give the reference value (the study carries none or several)")
        reference = float(ref[0])
    tol = None if spec["lsl"] is None or spec["usl"] is None else spec["usl"] - spec["lsl"]
    try:
        return Outcome(msa.bias(vals, reference, tol), q)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def linearity(study_id, process_variation) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d = rd.dropna(subset=["VALUE", "REFERENCE_VALUE"])
    if d.empty:
        raise InsufficientData(0, 1, "linearity needs readings with a reference value")
    try:
        return Outcome(msa.linearity(d["REFERENCE_VALUE"].to_numpy(dtype="float64"), d["VALUE"].to_numpy(dtype="float64"), process_variation), q)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def type1(study_id, k_pct, l_sigma, resolution, reference) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    if spec["lsl"] is None or spec["usl"] is None:
        raise PreconditionFailed("TOLERANCE_REQUIRED", "A Type 1 study needs a two-sided tolerance (LSL and USL)")
    vals, ref = _single_operator(rd)
    if reference is None:
        if len(ref) != 1:
            raise InvalidInput("give the reference value (the study carries none or several)")
        reference = float(ref[0])
    try:
        return Outcome(msa.type_1_gauge_study(vals, reference, spec["usl"] - spec["lsl"], k_pct, l_sigma, resolution), q)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def agreement(study_id, good) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d = rd.dropna(subset=["RATING"])
    if d.empty:
        raise InsufficientData(0, 1, "the study has no ratings")
    cube, parts, ops, trials = _cube(d, "RATING")
    ratings = {str(o): cube[:, i, :] for i, o in enumerate(ops)}
    std = None
    ref = d.groupby("PART_NO")["REFERENCE_VALUE"].first()
    if ref.notna().all():
        std = ref.loc[parts].to_numpy()
    try:
        return Outcome(msa.attribute_agreement_kappa(ratings, std, good), q)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def stability(study_id) -> Outcome:
    study, rd, spec, q = await _study(study_id)
    d = rd.dropna(subset=["VALUE"]).sort_values(["PART_NO", "TRIAL_NO"], kind="stable")
    ref = d["REFERENCE_VALUE"].dropna().unique()
    try:
        return Outcome(msa.gauge_stability(d["VALUE"].to_numpy(dtype="float64"), float(ref[0]) if len(ref) == 1 else None), q)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def uncertainty(req) -> Outcome:
    try:
        return Outcome(msa.measurement_uncertainty([s.model_dump() for s in req.sources], req.tolerance), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None
