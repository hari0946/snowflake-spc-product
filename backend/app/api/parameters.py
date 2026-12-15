# Import math, used to check for "not a number" values.
import math
# Import re, used for pattern matching on text.
import re
# Import the datetime type, used for the time windows.
from datetime import datetime
# Import Literal, which limits a setting to a short list of allowed words.
from typing import Literal

# Import pandas, a library for working with tables of data.
import pandas as pd
# Import the tools that build routes, read settings and read the request.
from fastapi import APIRouter, Depends, Query, Request
# Import the tools that describe request bodies.
from pydantic import BaseModel, Field

# Import the role name and the check that only quality engineers may pass.
from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
# Import the audit helpers that record who did what.
from app.audit import Actor, audit
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed
# Import the helper that builds the "meta" part of every answer.
from app.meta import build_meta
# Import the answer shapes for parameters.
from app.models.charts import PageStatisticsOut, ParameterListItemOut, ParameterOut, ProductReadingsOut
# Import the standard envelope and the UTC datetime type.
from app.models.schemas import Envelope, UtcDatetime
# Import the list of error answers shown in the API documentation.
from app.responses import ERROR_RESPONSES
# Import the service that builds the Statistics page; "page_svc" is a short name for it.
from app.services import page_statistics as page_svc

# A pattern that finds control characters, such as a new line, in text.
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
# Create the group of routes for parameters, under /api/v1/parameters.
router = APIRouter(prefix="/api/v1/parameters", tags=["parameters"], responses=ERROR_RESPONSES)


# Define a helper that turns a value into True or False, or None if it is empty.
def _b(v):
    # Return None if the value is missing or "not a number", otherwise True or False.
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else bool(v)


# Define the function that turns a database row into the parameter answer.
def parameter_out(row: dict) -> ParameterOut:
    # Start building the answer.
    return ParameterOut(
        # Put in the id, machine, tag and unit.
        param_id=int(row["PARAM_ID"]), machine_id=row["MACHINE_ID"], tag=row["TAG"], uom=row["UOM"],
        # Put in the lower limit, upper limit, target and resolution.
        lsl=row["LSL"], usl=row["USL"], target=row["TARGET"], resolution=row["RESOLUTION"],
        # Put in the one-sided flag, the control material flag and the expected drift flag.
        is_one_sided=row["IS_ONE_SIDED"], is_control_material=_b(row.get("IS_CONTROL_MATERIAL")), expected_drift=_b(row.get("EXPECTED_DRIFT")),
        # Put in the customer critical flag.
        is_customer_critical=_b(row.get("IS_CUSTOMER_CRITICAL")),
    )


# Define a helper that turns a value into text, or None if it is empty.
def _text(v):
    # Return None if the value is missing or "not a number", otherwise the value as text.
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


# Register a GET route that lists all parameters.
@router.get("", response_model=Envelope[list[ParameterListItemOut]])
# Define the function; it waits for the database and needs no input.
async def list_parameters() -> Envelope[list[ParameterListItemOut]]:
    # Description text: it only reads; each parameter comes with its products and their first and last reading times.
    """Read only. Every parameter with the products it has readings for, each with its first / last reading time and number of readings, so a client can offer a choice of
    readings. Like the other GET routes it needs no X-User / X-Role headers."""
    # Load the parameter catalogue from the database.
    res = await repo.fetch_parameter_catalog()
    # Start an empty dictionary of parameters, keyed by parameter id.
    items: dict[int, ParameterListItemOut] = {}
    # Go through each row of the catalogue.
    for r in res.frame.to_dict("records"):
        # Read the parameter id.
        pid = int(r["PARAM_ID"])
        # Look for a parameter that was already started.
        item = items.get(pid)
        # If this is the first row for the parameter, do the next line.
        if item is None:
            # Create the parameter entry with its machine, tag and unit, and no products yet.
            item = items[pid] = ParameterListItemOut(param_id=pid, machine_id=_text(r["MACHINE_ID"]), tag=_text(r["TAG"]), uom=_text(r["UOM"]), products=[])
        # If the row has readings for a product, do the next line.
        if pd.notna(r["N_READINGS"]) and int(r["N_READINGS"]) > 0:
            # Add the product with its first reading time.
            item.products.append(ProductReadingsOut(product_id=_text(r["PRODUCT_ID"]), first_at=pd.Timestamp(r["FIRST_AT"]).to_pydatetime(),
                                                    # Add the last reading time and the number of readings.
                                                    last_at=pd.Timestamp(r["LAST_AT"]).to_pydatetime(), n_readings=int(r["N_READINGS"])))
    # Return the list of parameters in an envelope.
    return Envelope(data=list(items.values()), meta=build_meta(res.query_id))


# Register a GET route that returns the Statistics page numbers for one parameter.
@router.get("/{param_id}/page-statistics", response_model=Envelope[PageStatisticsOut])
# Define the function; it waits for the database and takes these inputs.
async def get_page_statistics(
    # The request, the parameter id, the time window, and the machine.
    request: Request, param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str = Query(min_length=1),
    # The product, the subgroup size (2 to 25) and which group of results to calculate (quick or slow).
    product_id: str = Query(min_length=1), subgroup_size: int = Query(ge=2, le=25), group: Literal["quick", "slow"] = Query(),
    # The confidence level and the coverage level, each between 0 and 1.
    confidence: float = Query(default=0.95, gt=0, lt=1), coverage: float = Query(default=0.99, gt=0, lt=1),
    # Optional lower and upper specification limits typed for this request only.
    lsl: float | None = Query(default=None, allow_inf_nan=False), usl: float | None = Query(default=None, allow_inf_nan=False),
    # An optional target and an optional resolution typed for this request only.
    target: float | None = Query(default=None, allow_inf_nan=False), resolution: float | None = Query(default=None, gt=0, allow_inf_nan=False),
# The function promises to return an envelope with the page statistics.
) -> Envelope[PageStatisticsOut]:
    # Description text: it only reads and saves nothing; it explains the quick and slow groups and the typed limits.
    """Read only: saves nothing. The results of the Statistics page for one selection, each one the answer of its existing route, with identical database reads
    made once for the whole request. 'quick' and 'slow' are two groups so that the slow results do not hold back the others. Takes no headers and no
    min_n. Like the other GET routes it needs no X-User / X-Role headers.

    lsl / usl / target: specification limits typed by the person looking. They are used by this request only, for this parameter, instead of the stored ones;
    the usual limit checks apply and nothing is written."""
    # Collect the selection the person made: parameter, window, machine and product.
    selection = {"param_id": param_id, "from": from_.isoformat(), "to": to.isoformat(), "machine_id": machine_id, "product_id": product_id,
                 # Add the subgroup size, the confidence and the coverage.
                 "size": subgroup_size, "confidence": confidence, "coverage": coverage}
    # Use the typed limits for this request only, in place of the stored ones.
    with repo.typed_limits(param_id, {"LSL": lsl, "USL": usl, "TARGET": target, "RESOLUTION": resolution}):
        # Calculate the results of the chosen group.
        results = await page_svc.page_statistics(request.app, group, selection)
    # Collect the meta information of the answers that succeeded.
    metas = [r["body"]["meta"] for r in results.values() if r["status"] == 200 and "n_used" in r["body"].get("meta", {})]
    # Return the group and its results in an envelope, with the first meta information found.
    return Envelope(data=PageStatisticsOut(group=group, results=results), meta=metas[0] if metas else build_meta("page-statistics"))


# Register a GET route that returns one parameter.
@router.get("/{param_id}", response_model=Envelope[ParameterOut])
# Define the function; it takes the parameter id.
async def get_parameter(param_id: int) -> Envelope[ParameterOut]:
    # Load the parameter from the database.
    res = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if res.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Return the parameter in an envelope.
    return Envelope(data=parameter_out(res.row), meta=build_meta(res.query_id))


# Define the request body for changing a specification.
class SpecIn(BaseModel):
    # The new lower limit, empty unless given, and it must be a finite number.
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    # The new upper limit, empty unless given, and it must be a finite number.
    usl: float | None = Field(default=None, allow_inf_nan=False)
    # The new target, empty unless given, and it must be a finite number.
    target: float | None = Field(default=None, allow_inf_nan=False)
    # The reason for the change, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500)


# Register a PATCH route that changes the specification limits of a parameter.
@router.patch("/{param_id}/specification", response_model=Envelope[ParameterOut])
# Define the function; only a quality engineer may call it.
async def patch_specification(param_id: int, body: SpecIn, user: str = Depends(require_quality_engineer)) -> Envelope[ParameterOut]:
    # Description text: the old and new values, the user and the reason are audited, and control limits are never touched.
    """Change the specification limits of a parameter (DIM_PARAMETER). Role quality_engineer (403 otherwise); LSL must be below USL (409 INVALID_SPEC_LIMITS); the
    old and the new values, the user and the reason are audited. Control limits are never touched."""
    # Load the current parameter.
    cur = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if cur.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # If the reason holds a control character, do the next line.
    if _CTRL.search(body.reason):
        # Refuse because control characters are not allowed.
        raise InvalidInput("the reason may not contain control characters")
    # If both limits are given and the upper is not above the lower, do the next line.
    if body.lsl is not None and body.usl is not None and not body.usl > body.lsl:
        # Refuse because the lower limit must be below the upper limit.
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL", lsl=body.lsl, usl=body.usl)
    # Read the new target.
    t = body.target
    # If the target lies outside the new limits, do the next line.
    if t is not None and ((body.lsl is not None and t < body.lsl) or (body.usl is not None and t > body.usl)):
        # Refuse because the target must be inside the specification.
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "TARGET must lie inside the specification", lsl=body.lsl, usl=body.usl, target=t)
    # Save the new limits in the database.
    res = await repo.update_parameter_spec(param_id, body.lsl, body.usl, body.target)
    # Collect the old values, treating empty or "not a number" values as None.
    old = {k: (None if cur.row.get(k) is None or (isinstance(cur.row.get(k), float) and math.isnan(cur.row.get(k))) else float(cur.row.get(k))) for k in ("LSL", "USL", "TARGET")}
    # Write an audit record of the change.
    await audit(Actor(user, QUALITY_ENGINEER), "SPEC_CHANGE", "PARAMETER", param_id,
                # Put the old values, the new values and the reason in the audit record.
                {"old": {"lsl": old["LSL"], "usl": old["USL"], "target": old["TARGET"]}, "new": {"lsl": body.lsl, "usl": body.usl, "target": body.target}, "reason": body.reason}, res.query_id)
    # Build the new row from the old one and the new values.
    row = {**cur.row, "LSL": body.lsl, "USL": body.usl, "TARGET": body.target}
    # Return the changed parameter in an envelope.
    return Envelope(data=parameter_out(row), meta=build_meta(res.query_id))


# Define the request body for changing the flags of a parameter.
class FlagsIn(BaseModel):
    # Whether it is control material, empty if not changed.
    is_control_material: bool | None = None
    # Whether drift is expected, empty if not changed.
    expected_drift: bool | None = None
    # Whether it is customer critical, empty if not changed.
    is_customer_critical: bool | None = None
    # The reason for the change, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500)


# Register a PATCH route that changes the flags of a parameter.
@router.patch("/{param_id}/flags", response_model=Envelope[ParameterOut])
# Define the function; only a quality engineer may call it.
async def patch_flags(param_id: int, body: FlagsIn, user: str = Depends(require_quality_engineer)) -> Envelope[ParameterOut]:
    # Description text: it sets one or more flags, needs a reason of at least 10 characters and is audited.
    """Set IS_CONTROL_MATERIAL, EXPECTED_DRIFT and / or IS_CUSTOMER_CRITICAL on a parameter. Role quality_engineer (403 otherwise); a reason of at least 10 characters;
    the old and new values and the user are audited (PARAMETER_FLAGS_CHANGE)."""
    # Load the current parameter.
    cur = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if cur.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # If the reason holds a control character, do the next line.
    if _CTRL.search(body.reason):
        # Refuse because control characters are not allowed.
        raise InvalidInput("the reason may not contain control characters")
    # Collect only the flags that were given.
    changes = {k: v for k, v in (("IS_CONTROL_MATERIAL", body.is_control_material), ("EXPECTED_DRIFT", body.expected_drift), ("IS_CUSTOMER_CRITICAL", body.is_customer_critical)) if v is not None}
    # If no flag was given, do the next line.
    if not changes:
        # Refuse because at least one flag is needed.
        raise InvalidInput("give at least one flag to change")
    # Save the changed flags in the database.
    res = await repo.update_parameter_flags(param_id, changes)
    # Collect the old values of those flags.
    old = {k: _b(cur.row.get(k)) for k in changes}
    # Write an audit record with the old values, the new values and the reason.
    await audit(Actor(user, QUALITY_ENGINEER), "PARAMETER_FLAGS_CHANGE", "PARAMETER", param_id, {"old": old, "new": changes, "reason": body.reason}, res.query_id)
    # Return the changed parameter in an envelope.
    return Envelope(data=parameter_out({**cur.row, **changes}), meta=build_meta(res.query_id))


# Define the request body for accepting normality.
class NormalityAcceptanceIn(BaseModel):
    # The reason why normality is accepted, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500, description="why normality is accepted although the test rejects it (for example a very large n with a small skewness)")


# Define the answer after accepting normality.
class NormalityAcceptanceOut(BaseModel):
    # The parameter id.
    param_id: int
    # Who accepted it.
    accepted_by: str
    # The reason given.
    reason: str


# Register a POST route that records the acceptance of normality.
@router.post("/{param_id}/normality-acceptance", status_code=201, response_model=Envelope[NormalityAcceptanceOut])
# Define the function; only a quality engineer may call it.
async def post_normality_acceptance(param_id: int, body: NormalityAcceptanceIn, user: str = Depends(require_quality_engineer)):
    # Description text: it records an engineer's acceptance for the capability gate and is audited.
    """Record an engineer's acceptance of normality for the capability gate. Role quality_engineer; a reason of at least 10 characters; audited (NORMALITY_ACCEPTED)."""
    # Load the current parameter.
    cur = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if cur.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # If the reason holds a control character, do the next line.
    if _CTRL.search(body.reason):
        # Refuse because control characters are not allowed.
        raise InvalidInput("the reason may not contain control characters")
    # Write an audit record of the acceptance.
    await audit(Actor(user, QUALITY_ENGINEER), "NORMALITY_ACCEPTED", "PARAMETER", param_id, {"reason": body.reason.strip()}, cur.query_id)
    # Return who accepted it and why, in an envelope.
    return Envelope(data=NormalityAcceptanceOut(param_id=param_id, accepted_by=user, reason=body.reason.strip()), meta=build_meta(cur.query_id))


# Define one defect class in a request.
class DefectClassIn(BaseModel):
    # The name of the class, 1 to 100 characters.
    name: str = Field(min_length=1, max_length=100)
    # The weight of the class; it must be above zero.
    weight: float = Field(gt=0, allow_inf_nan=False)


# Define the request body for changing defect classes.
class DefectClassesIn(BaseModel):
    # The list of classes; 1 to 100 of them.
    classes: list[DefectClassIn] = Field(min_length=1, max_length=100)
    # The reason for the change, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500)
    # When the new weights start to apply; the current time if not given.
    effective_from: UtcDatetime | None = Field(default=None, description="when the new weights apply to the data (default: now); a baseline spanning this moment needs a split (409 BASELINE_SPLIT_REQUIRED)")


# Define one defect class in an answer.
class DefectClassOut(BaseModel):
    # The class id.
    defect_class_id: int
    # The class name.
    name: str
    # The class weight.
    weight: float


# Define the answer after changing defect classes.
class DefectClassesOut(BaseModel):
    # The parameter id.
    param_id: int
    # The list of classes.
    classes: list[DefectClassOut]
    # Whether anything changed.
    changed: bool
    # The ids of the limits that were closed.
    closed_limit_ids: list[int]
    # The charts that need new limits.
    charts_needing_new_limits: list[int]
    # When the change takes effect.
    effective_from: str


# Register a PUT route that sets the defect classes of a parameter.
@router.put("/{param_id}/defect-classes", response_model=Envelope[DefectClassesOut])
# Define the function; only a quality engineer may call it.
async def put_defect_classes(param_id: int, body: DefectClassesIn, user: str = Depends(require_quality_engineer)):
    # Description text: it adds or changes class weights (never deletes), is audited and closes the open limits of the demerit charts.
    """Add defect classes or change their weights (matched by name; a class is never deleted). A change is audited (DEFECT_CLASSES_CHANGED, before / after / reason) and starts a new
    limit version: the open frozen limits of the parameter's demerit charts are closed and must be frozen again from a baseline that starts after effective_from. Role quality_engineer."""
    # Import the date and time tools here, where they are needed.
    from datetime import datetime, timezone
    # Load the current parameter.
    cur = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if cur.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # If the reason holds a control character, do the next line.
    if _CTRL.search(body.reason):
        # Refuse because control characters are not allowed.
        raise InvalidInput("the reason may not contain control characters")
    # Clean up the class names.
    names = [c.name.strip() for c in body.classes]
    # If any name is empty, has control characters, or two names are the same, do the next line.
    if any(not n or _CTRL.search(n) for n in names) or len(set(n.lower() for n in names)) != len(names):
        # Refuse because names must be unique and clean.
        raise InvalidInput("class names must be unique, non-empty and free of control characters")
    # Load the current classes and their weights.
    before = {str(n): float(w) for _i, n, w in ((int(r["DEFECT_CLASS_ID"]), r["NAME"], r["WEIGHT"]) for _, r in (await repo.fetch_defect_classes(param_id)).frame.iterrows())}
    # Collect the new classes and weights.
    after_in = {n: float(c.weight) for n, c in zip(names, body.classes)}
    # Work out whether any weight is different.
    changed = any(before.get(n) != w for n, w in after_in.items())
    # Read the current time in UTC.
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    # Use the given start time, or the current time.
    eff = body.effective_from.replace(tzinfo=None) if body.effective_from is not None else now
    # Replace the classes in the database.
    res = await repo.replace_defect_classes(param_id, [(n, w) for n, w in after_in.items()])
    # Start an empty list of closed limits.
    closed: list[int] = []
    # Start an empty list of affected charts.
    charts: list[int] = []
    # If anything changed, do the next lines.
    if changed:
        # Import the helper that looks up a chart type.
        from app.services.charts import _chart_type
        # Go through each chart of the parameter.
        for _, ch in (await repo.fetch_charts_of_param(param_id)).frame.iterrows():
            # If the chart is not a demerit chart, do the next line.
            if not _chart_type(ch["CHART_TYPE"]).d_chart:
                # Skip it.
                continue
            # Remember this chart as needing new limits.
            charts.append(int(ch["CHART_ID"]))
            # Load all saved limits of the chart.
            lim = (await repo.fetch_limits(int(ch["CHART_ID"]), datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
            # Go through each limit.
            for _, lr in lim.iterrows():
                # If the limit is still open (has no end), do the next lines.
                if lr["VALID_TO"] is None or str(lr["VALID_TO"]) in ("NaT", "None", "nan"):
                    # Close it at the start time; if it was closed, do the next line.
                    if (await repo.close_limit(int(lr["LIMIT_ID"]), eff)).row.get("updated"):
                        # Remember its id.
                        closed.append(int(lr["LIMIT_ID"]))
        # Write an audit record of the change.
        await audit(Actor(user, QUALITY_ENGINEER), "DEFECT_CLASSES_CHANGED", "PARAMETER", param_id,
                    # Put the reason, the old and new weights, the start time and the closed limits in the audit record.
                    {"reason": body.reason.strip(), "before": before, "after": after_in, "effective_from": eff.isoformat(), "closed_limit_ids": closed}, res.query_id)
    # Build the answer with the classes and the flags.
    out = DefectClassesOut(param_id=param_id, classes=[DefectClassOut(defect_class_id=i, name=n, weight=w) for i, n, w in res.row["rows"]], changed=changed,
                           # Add the closed limits, the affected charts and the start time.
                           closed_limit_ids=closed, charts_needing_new_limits=charts, effective_from=eff.isoformat())
    # Return the answer in an envelope.
    return Envelope(data=out, meta=build_meta(res.query_id))


# Define the request body for a control lot.
class ControlLotIn(BaseModel):
    # The lot id, a safe label of up to 50 characters.
    lot_id: str = Field(min_length=1, max_length=50, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\- ]*$")
    # The level id, a safe label of up to 50 characters.
    level_id: str = Field(min_length=1, max_length=50, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\- ]*$")
    # The mean given by the manufacturer.
    assigned_mean: float = Field(allow_inf_nan=False)
    # The standard deviation given by the manufacturer; it must be above zero.
    assigned_sd: float = Field(gt=0, allow_inf_nan=False)
    # When the lot starts to be valid, empty unless given.
    valid_from: UtcDatetime | None = None
    # When the lot stops being valid, empty unless given.
    valid_to: UtcDatetime | None = None
    # Where the numbers come from, empty unless given.
    source: str | None = Field(default=None, max_length=200)
    # The reason, 10 to 500 characters.
    reason: str = Field(min_length=10, max_length=500)


# Define the answer for a control lot.
class ControlLotOut(BaseModel):
    # The lot id.
    lot_id: str
    # The parameter id.
    param_id: int
    # The level id.
    level_id: str
    # The assigned mean.
    assigned_mean: float
    # The assigned standard deviation.
    assigned_sd: float
    # When the lot starts to be valid.
    valid_from: str | None
    # When the lot stops being valid.
    valid_to: str | None
    # The source of the numbers.
    source: str | None
    # Who recorded it.
    created_by: str
    # A note that explains how corrections work.
    note: str


# Register a POST route that records a control lot.
@router.post("/{param_id}/control-lots", response_model=Envelope[ControlLotOut], status_code=201)
# Define the function; only a quality engineer may call it.
async def post_control_lot(param_id: int, body: ControlLotIn, user: str = Depends(require_quality_engineer)):
    # Description text: it records the manufacturer's mean and SD of a control lot; rows are only added, never overwritten.
    """Record the manufacturer-assigned mean and SD of a control lot (Levey-Jennings provisional lines until 20 results of the lot exist). Role quality_engineer; a reason of at
    least 10 characters; audited (CONTROL_LOT_ASSIGNED). Append only: a correction is a new row for the same lot (the newest row is current), never an overwrite."""
    # Import the date and time tools here, where they are needed.
    from datetime import datetime, timezone
    # Load the current parameter.
    cur = await repo.fetch_parameter(param_id)
    # If it does not exist, do the next line.
    if cur.row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Collect all the text fields to check.
    texts = [body.reason, body.lot_id, body.level_id, body.source or ""]
    # If any of them holds a control character, do the next line.
    if any(_CTRL.search(t) for t in texts):
        # Refuse because control characters are not allowed.
        raise InvalidInput("text fields may not contain control characters")
    # If both dates are given and the start is not before the end, do the next line.
    if body.valid_from is not None and body.valid_to is not None and not body.valid_from < body.valid_to:
        # Refuse because the start must be before the end.
        raise InvalidInput("valid_from must be before valid_to")
    # Read the current time in UTC.
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    # Build the row to save, starting with the lot, level, mean and standard deviation.
    row = {"lot_id": body.lot_id.strip(), "level_id": body.level_id.strip(), "assigned_mean": body.assigned_mean, "assigned_sd": body.assigned_sd, "valid_from": body.valid_from,
           # Add the end date, the source and the reason.
           "valid_to": body.valid_to, "source": body.source, "reason": body.reason.strip()}
    # Save the control lot in the database.
    res = await repo.insert_control_lot(param_id, row, user, now)
    # Write an audit record of the new lot.
    await audit(Actor(user, QUALITY_ENGINEER), "CONTROL_LOT_ASSIGNED", "PARAMETER", param_id, {**row, "valid_from": str(body.valid_from), "valid_to": str(body.valid_to)}, res.query_id)
    # Build the answer with the lot, the parameter, the level and the numbers.
    out = ControlLotOut(lot_id=row["lot_id"], param_id=param_id, level_id=row["level_id"], assigned_mean=body.assigned_mean, assigned_sd=body.assigned_sd,
                        # Add the dates as text.
                        valid_from=None if body.valid_from is None else body.valid_from.isoformat(), valid_to=None if body.valid_to is None else body.valid_to.isoformat(),
                        # Add the source, who created it and a note about corrections.
                        source=body.source, created_by=user, note="a correction is a new row; the newest row of a lot is the current one")
    # Return the answer in an envelope.
    return Envelope(data=out, meta=build_meta(res.query_id))
