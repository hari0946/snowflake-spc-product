# Import the tools for routes, rules that run first and query values.
from fastapi import APIRouter, Depends, Query

# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit, get_actor

# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES

# Import the database helper functions.
from app.db import repo
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the readings requests and answers.
from app.models.schemas import Envelope, ReadingOut, ReadingsBatchIn, ReadingsBatchOut

# Create a router for the readings addresses, with error answers documented.
router = APIRouter(prefix="/api/v1/readings", tags=["readings"], responses=ERROR_RESPONSES)


# Make a POST route that saves readings and answers with status 201.
@router.post("", response_model=Envelope[ReadingsBatchOut], status_code=201)
# Define the function that saves a batch of readings.
async def ingest_readings(body: ReadingsBatchIn, actor: Actor = Depends(get_actor)) -> Envelope[ReadingsBatchOut]:
    # measured_at is already UTC (UtcDatetime); strip tzinfo for TIMESTAMP_NTZ
    # Build a list of rows to save.
    rows = [
        # Take the sensor and the time without time zone.
        {"sensor_id": r.sensor_id, "measured_at": r.measured_at.replace(tzinfo=None),
         # Take the value and the subgroup.
         "value": r.value, "subgroup_id": r.subgroup_id}
        # Do this for every reading in the batch.
        for r in body.readings
    ]
    # Save the rows in the database.
    res = await repo.insert_readings(rows)
    # Write an audit trail entry with the number of rows and the sensors.
    await audit(actor, "READINGS_INGEST", "READINGS", None, {"rows": res.rowcount, "sensors": sorted({r_["sensor_id"] for r_ in rows})}, res.query_id)
    # Return the answer.
    return Envelope(
        # Say how many readings were saved.
        data=ReadingsBatchOut(ingested=res.rowcount),
        # Add the meta information.
        meta=build_meta(res.query_id),
    )


# Make a GET route that lists readings.
@router.get("", response_model=Envelope[list[ReadingOut]])
# Define the function that lists readings.
async def list_readings(
    # The sensor to list, 1 to 128 characters.
    sensor_id: str = Query(min_length=1, max_length=128),
    # How many readings to give, from 1 to 1000; the default is 100.
    limit: int = Query(default=100, ge=1, le=1000),
# The function answers with a list of readings.
) -> Envelope[list[ReadingOut]]:
    # Read the readings of the sensor from the database.
    res = await repo.select_readings(sensor_id, limit)
    # Turn empty values into None so they can be sent as nothing.
    df = res.frame.astype(object).where(res.frame.notna(), None)
    # Start building the list of answers.
    items = [
        # Build one reading answer.
        ReadingOut(
            # Take the id, sensor, time and value from the row.
            reading_id=r["READING_ID"], sensor_id=r["SENSOR_ID"], measured_at=r["MEASURED_AT"],
            # Take the subgroup and the time it was saved.
            value=r["VALUE"], subgroup_id=r["SUBGROUP_ID"], ingested_at=r["INGESTED_AT"],
        )
        # Do this for every row of the table.
        for r in df.to_dict("records")
    ]
    # Return the list and the meta information.
    return Envelope(data=items, meta=build_meta(res.query_id))
