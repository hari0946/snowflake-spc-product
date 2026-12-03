from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.audit import Actor, audit, get_actor

from app import appconfig, executor
from app.db import repo
from app.errors import InvalidInput
from app.meta import build_meta
from app.models.readings_upload import RecordsUploadOut, UploadedParameterOut, UploadOut
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services.csv_defect_records import parse_defect_records_csv
from app.services.csv_defects import parse_defects_csv
from app.services.csv_events import parse_events_csv
from app.services.csv_inspections import parse_inspections_csv
from app.services.csv_readings import parse_readings_csv

router = APIRouter(prefix="/api/v1/readings", tags=["readings"], responses=ERROR_RESPONSES)


@router.post("/csv", response_model=Envelope[UploadOut], status_code=201)
async def upload_readings_csv(
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,VALUE,QUALITY"),
    replace: bool = Query(default=False, description="reload a MACHINE_ID+TAG that already has uploaded data"),
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="lower specification limit for every NEW measurement in a file that has no LSL column"),
    usl: float | None = Query(default=None, allow_inf_nan=False, description="upper specification limit, likewise"),
    actor: Actor = Depends(get_actor),
) -> Envelope[UploadOut]:
    max_rows = appconfig.get_max_rows()
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    frame = await executor.run_light(parse_readings_csv, raw, max_rows, lsl, usl)
    res = await repo.upload_readings(frame, replace)
    await audit(actor, "READINGS_UPLOAD", "READINGS", None, {"rows_loaded": res.rows_loaded, "replace": replace, "parameters": res.parameters}, res.query_id)
    data = UploadOut(
        rows_loaded=res.rows_loaded,
        parameters=[UploadedParameterOut(**p) for p in res.parameters],
        from_=res.first_ts, to=res.last_ts,
    )
    return Envelope(data=data, meta=build_meta(res.query_id))


inspections_router = APIRouter(prefix="/api/v1/inspections", tags=["inspections"], responses=ERROR_RESPONSES)


@inspections_router.post("/csv", response_model=Envelope[UploadOut], status_code=201)
async def upload_inspections_csv(
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS[,OPPORTUNITIES]"),
    actor: Actor = Depends(get_actor),
) -> Envelope[UploadOut]:
    """Saves inspection counts (the records behind the P, NP, C, U, Laney, Z and exact-limits charts). Whole file or nothing; records that already exist are
    refused (409), never replaced."""
    max_rows = appconfig.get_max_rows()
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    frame = await executor.run_light(parse_inspections_csv, raw, max_rows)
    res = await repo.upload_inspections(frame)
    await audit(actor, "INSPECTIONS_UPLOAD", "INSPECTIONS", None, {"rows_loaded": res.rows_loaded, "parameters": res.parameters}, res.query_id)
    data = UploadOut(rows_loaded=res.rows_loaded, parameters=[UploadedParameterOut(**p) for p in res.parameters], from_=res.first_ts, to=res.last_ts)
    return Envelope(data=data, meta=build_meta(res.query_id))


events_router = APIRouter(prefix="/api/v1/events", tags=["events"], responses=ERROR_RESPONSES)
defects_router = APIRouter(prefix="/api/v1/defects", tags=["inspections"], responses=ERROR_RESPONSES)


def _records_answer(res) -> Envelope[RecordsUploadOut]:
    return Envelope(data=RecordsUploadOut(rows_loaded=res.rows_loaded, items=res.items, from_=res.first_ts, to=res.last_ts), meta=build_meta(res.query_id))


@events_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
async def upload_events_csv(
    file: UploadFile = File(description="CSV with header MACHINE_ID,EVENT_TYPE,STARTED_AT[,ENDED_AT,NOTE]"),
    actor: Actor = Depends(get_actor),
) -> Envelope[RecordsUploadOut]:
    """Saves event records (the records behind the G, T and CCC charts). Whole file or nothing; a record that exists already refuses the file (409)."""
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    frame = await executor.run_light(parse_events_csv, raw, appconfig.get_max_rows())
    res = await repo.upload_events(frame)
    await audit(actor, "EVENTS_UPLOAD", "EVENTS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    return _records_answer(res)


@defects_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
async def upload_defects_csv(
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT"),
    actor: Actor = Depends(get_actor),
) -> Envelope[RecordsUploadOut]:
    """Saves defect classes and per-class defect counts of inspections that exist already (the records behind the Demerit and Pareto charts). Whole file or
    nothing; counts that exist already refuse the file (409)."""
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    frame = await executor.run_light(parse_defects_csv, raw, appconfig.get_max_rows())
    res = await repo.upload_defects(frame)
    await audit(actor, "DEFECTS_UPLOAD", "DEFECTS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    return _records_answer(res)


records_router = APIRouter(prefix="/api/v1/defect-records", tags=["inspections"], responses=ERROR_RESPONSES)


@records_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
async def upload_defect_records_csv(
    file: UploadFile = File(description="CSV with the column RECORD_TYPE (INSPECTION, EVENT or DEFECT) and the columns of each kind"),
    actor: Actor = Depends(get_actor),
) -> Envelope[RecordsUploadOut]:
    """The defect file: inspection counts, event records and defect classes with counts in ONE file, saved in ONE transaction (all or nothing). Records that
    exist already refuse the whole file (409); nothing is replaced."""
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    parts = await executor.run_light(parse_defect_records_csv, raw, appconfig.get_max_rows())
    res = await repo.upload_defect_records(parts["inspections"], parts["events"], parts["defects"])
    await audit(actor, "DEFECT_RECORDS_UPLOAD", "DEFECT_RECORDS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    return _records_answer(res)
