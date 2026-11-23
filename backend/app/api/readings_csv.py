from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.audit import Actor, audit, get_actor

from app import appconfig, executor
from app.db import repo
from app.errors import InvalidInput
from app.meta import build_meta
from app.models.readings_upload import UploadedParameterOut, UploadOut
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services.csv_readings import parse_readings_csv

router = APIRouter(prefix="/api/v1/readings", tags=["readings"], responses=ERROR_RESPONSES)


@router.post("/csv", response_model=Envelope[UploadOut], status_code=201)
async def upload_readings_csv(
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,VALUE,QUALITY"),
    replace: bool = Query(default=False, description="reload a MACHINE_ID+TAG that already has uploaded data"),
    actor: Actor = Depends(get_actor),
) -> Envelope[UploadOut]:
    max_rows = appconfig.get_max_rows()
    raw = await file.read()
    if not raw:
        raise InvalidInput("the file is empty")
    frame = await executor.run_light(parse_readings_csv, raw, max_rows)
    res = await repo.upload_readings(frame, replace)
    await audit(actor, "READINGS_UPLOAD", "READINGS", None, {"rows_loaded": res.rows_loaded, "replace": replace, "parameters": res.parameters}, res.query_id)
    data = UploadOut(
        rows_loaded=res.rows_loaded,
        parameters=[UploadedParameterOut(**p) for p in res.parameters],
        from_=res.first_ts, to=res.last_ts,
    )
    return Envelope(data=data, meta=build_meta(res.query_id))
