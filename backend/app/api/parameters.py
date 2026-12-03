import math
import re
from datetime import datetime
from typing import Literal

import pandas as pd
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from app.api.auth import QUALITY_ENGINEER, require_quality_engineer
from app.audit import Actor, audit
from app.db import repo
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed
from app.meta import build_meta
from app.models.charts import PageStatisticsOut, ParameterListItemOut, ParameterOut, ProductReadingsOut
from app.models.schemas import Envelope, UtcDatetime
from app.responses import ERROR_RESPONSES
from app.services import page_statistics as page_svc

_CTRL = re.compile(r"[\x00-\x1f\x7f]")
router = APIRouter(prefix="/api/v1/parameters", tags=["parameters"], responses=ERROR_RESPONSES)


def _b(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else bool(v)


def parameter_out(row: dict) -> ParameterOut:
    return ParameterOut(
        param_id=int(row["PARAM_ID"]), machine_id=row["MACHINE_ID"], tag=row["TAG"], uom=row["UOM"],
        lsl=row["LSL"], usl=row["USL"], target=row["TARGET"], resolution=row["RESOLUTION"],
        is_one_sided=row["IS_ONE_SIDED"], is_control_material=_b(row.get("IS_CONTROL_MATERIAL")), expected_drift=_b(row.get("EXPECTED_DRIFT")),
        is_customer_critical=_b(row.get("IS_CUSTOMER_CRITICAL")),
    )


def _text(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


@router.get("", response_model=Envelope[list[ParameterListItemOut]])
async def list_parameters() -> Envelope[list[ParameterListItemOut]]:
    """Read only. Every parameter with the products it has readings for, each with its first / last reading time and number of readings, so a client can offer a choice of
    readings. Like the other GET routes it needs no X-User / X-Role headers."""
    res = await repo.fetch_parameter_catalog()
    items: dict[int, ParameterListItemOut] = {}
    for r in res.frame.to_dict("records"):
        pid = int(r["PARAM_ID"])
        item = items.get(pid)
        if item is None:
            item = items[pid] = ParameterListItemOut(param_id=pid, machine_id=_text(r["MACHINE_ID"]), tag=_text(r["TAG"]), uom=_text(r["UOM"]), products=[])
        if pd.notna(r["N_READINGS"]) and int(r["N_READINGS"]) > 0:
            item.products.append(ProductReadingsOut(product_id=_text(r["PRODUCT_ID"]), first_at=pd.Timestamp(r["FIRST_AT"]).to_pydatetime(),
                                                    last_at=pd.Timestamp(r["LAST_AT"]).to_pydatetime(), n_readings=int(r["N_READINGS"])))
    return Envelope(data=list(items.values()), meta=build_meta(res.query_id))


@router.get("/{param_id}/page-statistics", response_model=Envelope[PageStatisticsOut])
async def get_page_statistics(
    request: Request, param_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), machine_id: str = Query(min_length=1),
    product_id: str = Query(min_length=1), subgroup_size: int = Query(ge=2, le=25), group: Literal["quick", "slow"] = Query(),
    confidence: float = Query(default=0.95, gt=0, lt=1), coverage: float = Query(default=0.99, gt=0, lt=1),
    lsl: float | None = Query(default=None, allow_inf_nan=False), usl: float | None = Query(default=None, allow_inf_nan=False),
    target: float | None = Query(default=None, allow_inf_nan=False), resolution: float | None = Query(default=None, gt=0, allow_inf_nan=False),
) -> Envelope[PageStatisticsOut]:
    """Read only: saves nothing. The results of the Statistics page for one selection, each one the answer of its existing route, with identical database reads
    made once for the whole request. 'quick' and 'slow' are two groups so that the slow results do not hold back the others. Takes no headers and no
    min_n. Like the other GET routes it needs no X-User / X-Role headers.

    lsl / usl / target: specification limits typed by the person looking. They are used by this request only, for this parameter, instead of the stored ones;
    the usual limit checks apply and nothing is written."""
    selection = {"param_id": param_id, "from": from_.isoformat(), "to": to.isoformat(), "machine_id": machine_id, "product_id": product_id,
                 "size": subgroup_size, "confidence": confidence, "coverage": coverage}
    with repo.typed_limits(param_id, {"LSL": lsl, "USL": usl, "TARGET": target, "RESOLUTION": resolution}):
        results = await page_svc.page_statistics(request.app, group, selection)
    metas = [r["body"]["meta"] for r in results.values() if r["status"] == 200 and "n_used" in r["body"].get("meta", {})]
    return Envelope(data=PageStatisticsOut(group=group, results=results), meta=metas[0] if metas else build_meta("page-statistics"))


@router.get("/{param_id}", response_model=Envelope[ParameterOut])
async def get_parameter(param_id: int) -> Envelope[ParameterOut]:
    res = await repo.fetch_parameter(param_id)
    if res.row is None:
        raise ParameterNotFound(param_id)
    return Envelope(data=parameter_out(res.row), meta=build_meta(res.query_id))


class SpecIn(BaseModel):
    lsl: float | None = Field(default=None, allow_inf_nan=False)
    usl: float | None = Field(default=None, allow_inf_nan=False)
    target: float | None = Field(default=None, allow_inf_nan=False)
    reason: str = Field(min_length=10, max_length=500)


@router.patch("/{param_id}/specification", response_model=Envelope[ParameterOut])
async def patch_specification(param_id: int, body: SpecIn, user: str = Depends(require_quality_engineer)) -> Envelope[ParameterOut]:
    """Change the specification limits of a parameter (DIM_PARAMETER). Role quality_engineer (403 otherwise); LSL must be below USL (409 INVALID_SPEC_LIMITS); the
    old and the new values, the user and the reason are audited. Control limits are never touched."""
    cur = await repo.fetch_parameter(param_id)
    if cur.row is None:
        raise ParameterNotFound(param_id)
    if _CTRL.search(body.reason):
        raise InvalidInput("the reason may not contain control characters")
    if body.lsl is not None and body.usl is not None and not body.usl > body.lsl:
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL", lsl=body.lsl, usl=body.usl)
    t = body.target
    if t is not None and ((body.lsl is not None and t < body.lsl) or (body.usl is not None and t > body.usl)):
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "TARGET must lie inside the specification", lsl=body.lsl, usl=body.usl, target=t)
    res = await repo.update_parameter_spec(param_id, body.lsl, body.usl, body.target)
    old = {k: (None if cur.row.get(k) is None or (isinstance(cur.row.get(k), float) and math.isnan(cur.row.get(k))) else float(cur.row.get(k))) for k in ("LSL", "USL", "TARGET")}
    await audit(Actor(user, QUALITY_ENGINEER), "SPEC_CHANGE", "PARAMETER", param_id,
                {"old": {"lsl": old["LSL"], "usl": old["USL"], "target": old["TARGET"]}, "new": {"lsl": body.lsl, "usl": body.usl, "target": body.target}, "reason": body.reason}, res.query_id)
    row = {**cur.row, "LSL": body.lsl, "USL": body.usl, "TARGET": body.target}
    return Envelope(data=parameter_out(row), meta=build_meta(res.query_id))


class FlagsIn(BaseModel):
    is_control_material: bool | None = None
    expected_drift: bool | None = None
    is_customer_critical: bool | None = None
    reason: str = Field(min_length=10, max_length=500)


@router.patch("/{param_id}/flags", response_model=Envelope[ParameterOut])
async def patch_flags(param_id: int, body: FlagsIn, user: str = Depends(require_quality_engineer)) -> Envelope[ParameterOut]:
    """Set IS_CONTROL_MATERIAL, EXPECTED_DRIFT and / or IS_CUSTOMER_CRITICAL on a parameter. Role quality_engineer (403 otherwise); a reason of at least 10 characters;
    the old and new values and the user are audited (PARAMETER_FLAGS_CHANGE)."""
    cur = await repo.fetch_parameter(param_id)
    if cur.row is None:
        raise ParameterNotFound(param_id)
    if _CTRL.search(body.reason):
        raise InvalidInput("the reason may not contain control characters")
    changes = {k: v for k, v in (("IS_CONTROL_MATERIAL", body.is_control_material), ("EXPECTED_DRIFT", body.expected_drift), ("IS_CUSTOMER_CRITICAL", body.is_customer_critical)) if v is not None}
    if not changes:
        raise InvalidInput("give at least one flag to change")
    res = await repo.update_parameter_flags(param_id, changes)
    old = {k: _b(cur.row.get(k)) for k in changes}
    await audit(Actor(user, QUALITY_ENGINEER), "PARAMETER_FLAGS_CHANGE", "PARAMETER", param_id, {"old": old, "new": changes, "reason": body.reason}, res.query_id)
    return Envelope(data=parameter_out({**cur.row, **changes}), meta=build_meta(res.query_id))


class NormalityAcceptanceIn(BaseModel):
    reason: str = Field(min_length=10, max_length=500, description="why normality is accepted although the test rejects it (for example a very large n with a small skewness)")


class NormalityAcceptanceOut(BaseModel):
    param_id: int
    accepted_by: str
    reason: str


@router.post("/{param_id}/normality-acceptance", status_code=201, response_model=Envelope[NormalityAcceptanceOut])
async def post_normality_acceptance(param_id: int, body: NormalityAcceptanceIn, user: str = Depends(require_quality_engineer)):
    """Record an engineer's acceptance of normality for the capability gate. Role quality_engineer; a reason of at least 10 characters; audited (NORMALITY_ACCEPTED)."""
    cur = await repo.fetch_parameter(param_id)
    if cur.row is None:
        raise ParameterNotFound(param_id)
    if _CTRL.search(body.reason):
        raise InvalidInput("the reason may not contain control characters")
    await audit(Actor(user, QUALITY_ENGINEER), "NORMALITY_ACCEPTED", "PARAMETER", param_id, {"reason": body.reason.strip()}, cur.query_id)
    return Envelope(data=NormalityAcceptanceOut(param_id=param_id, accepted_by=user, reason=body.reason.strip()), meta=build_meta(cur.query_id))


class DefectClassIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    weight: float = Field(gt=0, allow_inf_nan=False)


class DefectClassesIn(BaseModel):
    classes: list[DefectClassIn] = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=10, max_length=500)
    effective_from: UtcDatetime | None = Field(default=None, description="when the new weights apply to the data (default: now); a baseline spanning this moment needs a split (409 BASELINE_SPLIT_REQUIRED)")


class DefectClassOut(BaseModel):
    defect_class_id: int
    name: str
    weight: float


class DefectClassesOut(BaseModel):
    param_id: int
    classes: list[DefectClassOut]
    changed: bool
    closed_limit_ids: list[int]
    charts_needing_new_limits: list[int]
    effective_from: str


@router.put("/{param_id}/defect-classes", response_model=Envelope[DefectClassesOut])
async def put_defect_classes(param_id: int, body: DefectClassesIn, user: str = Depends(require_quality_engineer)):
    """Add defect classes or change their weights (matched by name; a class is never deleted). A change is audited (DEFECT_CLASSES_CHANGED, before / after / reason) and starts a new
    limit version: the open frozen limits of the parameter's demerit charts are closed and must be frozen again from a baseline that starts after effective_from. Role quality_engineer."""
    from datetime import datetime, timezone
    cur = await repo.fetch_parameter(param_id)
    if cur.row is None:
        raise ParameterNotFound(param_id)
    if _CTRL.search(body.reason):
        raise InvalidInput("the reason may not contain control characters")
    names = [c.name.strip() for c in body.classes]
    if any(not n or _CTRL.search(n) for n in names) or len(set(n.lower() for n in names)) != len(names):
        raise InvalidInput("class names must be unique, non-empty and free of control characters")
    before = {str(n): float(w) for _i, n, w in ((int(r["DEFECT_CLASS_ID"]), r["NAME"], r["WEIGHT"]) for _, r in (await repo.fetch_defect_classes(param_id)).frame.iterrows())}
    after_in = {n: float(c.weight) for n, c in zip(names, body.classes)}
    changed = any(before.get(n) != w for n, w in after_in.items())
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    eff = body.effective_from.replace(tzinfo=None) if body.effective_from is not None else now
    res = await repo.replace_defect_classes(param_id, [(n, w) for n, w in after_in.items()])
    closed: list[int] = []
    charts: list[int] = []
    if changed:
        from app.services.charts import _chart_type
        for _, ch in (await repo.fetch_charts_of_param(param_id)).frame.iterrows():
            if not _chart_type(ch["CHART_TYPE"]).d_chart:
                continue
            charts.append(int(ch["CHART_ID"]))
            lim = (await repo.fetch_limits(int(ch["CHART_ID"]), datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
            for _, lr in lim.iterrows():
                if lr["VALID_TO"] is None or str(lr["VALID_TO"]) in ("NaT", "None", "nan"):
                    if (await repo.close_limit(int(lr["LIMIT_ID"]), eff)).row.get("updated"):
                        closed.append(int(lr["LIMIT_ID"]))
        await audit(Actor(user, QUALITY_ENGINEER), "DEFECT_CLASSES_CHANGED", "PARAMETER", param_id,
                    {"reason": body.reason.strip(), "before": before, "after": after_in, "effective_from": eff.isoformat(), "closed_limit_ids": closed}, res.query_id)
    out = DefectClassesOut(param_id=param_id, classes=[DefectClassOut(defect_class_id=i, name=n, weight=w) for i, n, w in res.row["rows"]], changed=changed,
                           closed_limit_ids=closed, charts_needing_new_limits=charts, effective_from=eff.isoformat())
    return Envelope(data=out, meta=build_meta(res.query_id))


class ControlLotIn(BaseModel):
    lot_id: str = Field(min_length=1, max_length=50, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\- ]*$")
    level_id: str = Field(min_length=1, max_length=50, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\- ]*$")
    assigned_mean: float = Field(allow_inf_nan=False)
    assigned_sd: float = Field(gt=0, allow_inf_nan=False)
    valid_from: UtcDatetime | None = None
    valid_to: UtcDatetime | None = None
    source: str | None = Field(default=None, max_length=200)
    reason: str = Field(min_length=10, max_length=500)


class ControlLotOut(BaseModel):
    lot_id: str
    param_id: int
    level_id: str
    assigned_mean: float
    assigned_sd: float
    valid_from: str | None
    valid_to: str | None
    source: str | None
    created_by: str
    note: str


@router.post("/{param_id}/control-lots", response_model=Envelope[ControlLotOut], status_code=201)
async def post_control_lot(param_id: int, body: ControlLotIn, user: str = Depends(require_quality_engineer)):
    """Record the manufacturer-assigned mean and SD of a control lot (Levey-Jennings provisional lines until 20 results of the lot exist). Role quality_engineer; a reason of at
    least 10 characters; audited (CONTROL_LOT_ASSIGNED). Append only: a correction is a new row for the same lot (the newest row is current), never an overwrite."""
    from datetime import datetime, timezone
    cur = await repo.fetch_parameter(param_id)
    if cur.row is None:
        raise ParameterNotFound(param_id)
    texts = [body.reason, body.lot_id, body.level_id, body.source or ""]
    if any(_CTRL.search(t) for t in texts):
        raise InvalidInput("text fields may not contain control characters")
    if body.valid_from is not None and body.valid_to is not None and not body.valid_from < body.valid_to:
        raise InvalidInput("valid_from must be before valid_to")
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    row = {"lot_id": body.lot_id.strip(), "level_id": body.level_id.strip(), "assigned_mean": body.assigned_mean, "assigned_sd": body.assigned_sd, "valid_from": body.valid_from,
           "valid_to": body.valid_to, "source": body.source, "reason": body.reason.strip()}
    res = await repo.insert_control_lot(param_id, row, user, now)
    await audit(Actor(user, QUALITY_ENGINEER), "CONTROL_LOT_ASSIGNED", "PARAMETER", param_id, {**row, "valid_from": str(body.valid_from), "valid_to": str(body.valid_to)}, res.query_id)
    out = ControlLotOut(lot_id=row["lot_id"], param_id=param_id, level_id=row["level_id"], assigned_mean=body.assigned_mean, assigned_sd=body.assigned_sd,
                        valid_from=None if body.valid_from is None else body.valid_from.isoformat(), valid_to=None if body.valid_to is None else body.valid_to.isoformat(),
                        source=body.source, created_by=user, note="a correction is a new row; the newest row of a lot is the current one")
    return Envelope(data=out, meta=build_meta(res.query_id))
