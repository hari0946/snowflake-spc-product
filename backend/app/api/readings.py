from fastapi import APIRouter, Depends, Query

from app.audit import Actor, audit, get_actor

from app.responses import ERROR_RESPONSES

from app.db import repo
from app.meta import build_meta
from app.models.schemas import Envelope, ReadingOut, ReadingsBatchIn, ReadingsBatchOut

router = APIRouter(prefix="/api/v1/readings", tags=["readings"], responses=ERROR_RESPONSES)


@router.post("", response_model=Envelope[ReadingsBatchOut], status_code=201)
async def ingest_readings(body: ReadingsBatchIn, actor: Actor = Depends(get_actor)) -> Envelope[ReadingsBatchOut]:
    # measured_at is already UTC (UtcDatetime); strip tzinfo for TIMESTAMP_NTZ
    rows = [
        {"sensor_id": r.sensor_id, "measured_at": r.measured_at.replace(tzinfo=None),
         "value": r.value, "subgroup_id": r.subgroup_id}
        for r in body.readings
    ]
    res = await repo.insert_readings(rows)
    await audit(actor, "READINGS_INGEST", "READINGS", None, {"rows": res.rowcount, "sensors": sorted({r_["sensor_id"] for r_ in rows})}, res.query_id)
    return Envelope(
        data=ReadingsBatchOut(ingested=res.rowcount),
        meta=build_meta(res.query_id),
    )


@router.get("", response_model=Envelope[list[ReadingOut]])
async def list_readings(
    sensor_id: str = Query(min_length=1, max_length=128),
    limit: int = Query(default=100, ge=1, le=1000),
) -> Envelope[list[ReadingOut]]:
    res = await repo.select_readings(sensor_id, limit)
    df = res.frame.astype(object).where(res.frame.notna(), None)
    items = [
        ReadingOut(
            reading_id=r["READING_ID"], sensor_id=r["SENSOR_ID"], measured_at=r["MEASURED_AT"],
            value=r["VALUE"], subgroup_id=r["SUBGROUP_ID"], ingested_at=r["INGESTED_AT"],
        )
        for r in df.to_dict("records")
    ]
    return Envelope(data=items, meta=build_meta(res.query_id))
