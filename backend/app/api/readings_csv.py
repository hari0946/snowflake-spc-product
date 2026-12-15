# Import the tools that build web routes, read uploaded files and read URL query settings.
from fastapi import APIRouter, Depends, File, Query, UploadFile

# Import the audit helpers that record who did what.
from app.audit import Actor, audit, get_actor

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the error used when the caller sends bad input.
from app.errors import InvalidInput
# Import the helper that builds the "meta" part of every answer.
from app.meta import build_meta
# Import the data shapes used for the upload answers.
from app.models.readings_upload import RecordsUploadOut, UploadedParameterOut, UploadOut
# Import the standard envelope that wraps every answer.
from app.models.schemas import Envelope
# Import the list of error answers shown in the API documentation.
from app.responses import ERROR_RESPONSES
# Import the function that reads the defect records file.
from app.services.csv_defect_records import parse_defect_records_csv
# Import the function that reads the defects file.
from app.services.csv_defects import parse_defects_csv
# Import the function that reads the events file.
from app.services.csv_events import parse_events_csv
# Import the function that reads the inspections file.
from app.services.csv_inspections import parse_inspections_csv
# Import the function that reads the readings file.
from app.services.csv_readings import parse_readings_csv

# Create the group of routes for readings; every route here starts with /api/v1/readings.
router = APIRouter(prefix="/api/v1/readings", tags=["readings"], responses=ERROR_RESPONSES)


# Register a POST route at /csv that answers with status 201 (created).
@router.post("/csv", response_model=Envelope[UploadOut], status_code=201)
# Define the function that handles the readings file upload; it waits for slow work (async).
async def upload_readings_csv(
    # The uploaded file; the description says which columns the CSV must have.
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,VALUE,QUALITY"),
    # A yes/no setting: reload a machine and tag that already has uploaded data.
    replace: bool = Query(default=False, description="reload a MACHINE_ID+TAG that already has uploaded data"),
    # An optional lower specification limit for new measurements when the file has no LSL column.
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="lower specification limit for every NEW measurement in a file that has no LSL column"),
    # An optional upper specification limit, used in the same way.
    usl: float | None = Query(default=None, allow_inf_nan=False, description="upper specification limit, likewise"),
    # Find out who is making the request, so the action can be recorded.
    actor: Actor = Depends(get_actor),
# The function promises to return an envelope holding the upload result.
) -> Envelope[UploadOut]:
    # Read the maximum number of rows allowed per file from the settings.
    max_rows = appconfig.get_max_rows()
    # Read the whole uploaded file into memory as raw bytes (waits until it is read).
    raw = await file.read()
    # If the file has no bytes at all, do the next line.
    if not raw:
        # Refuse the upload with a clear message because the file is empty.
        raise InvalidInput("the file is empty")
    # Parse the CSV into a table of readings on a worker thread so the server stays responsive.
    frame = await executor.run_light(parse_readings_csv, raw, max_rows, lsl, usl)
    # Save the parsed readings into the database; replace old data only if asked.
    res = await repo.upload_readings(frame, replace)
    # Write an audit record saying who uploaded how many rows.
    await audit(actor, "READINGS_UPLOAD", "READINGS", None, {"rows_loaded": res.rows_loaded, "replace": replace, "parameters": res.parameters}, res.query_id)
    # Start building the answer object that describes what was loaded.
    data = UploadOut(
        # Put in how many rows were saved.
        rows_loaded=res.rows_loaded,
        # Put in the list of parameters (machine and tag pairs) that were saved.
        parameters=[UploadedParameterOut(**p) for p in res.parameters],
        # Put in the first and last reading times of the upload.
        from_=res.first_ts, to=res.last_ts,
    )
    # Return the answer wrapped in the standard envelope together with the meta information.
    return Envelope(data=data, meta=build_meta(res.query_id))


# Create the group of routes for inspection counts, starting at /api/v1/inspections.
inspections_router = APIRouter(prefix="/api/v1/inspections", tags=["inspections"], responses=ERROR_RESPONSES)


# Register a POST route at /csv for uploading inspection counts.
@inspections_router.post("/csv", response_model=Envelope[UploadOut], status_code=201)
# Define the function that handles the inspections file upload.
async def upload_inspections_csv(
    # The uploaded file; the description lists the required columns.
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,SAMPLE_SIZE,DEFECTIVES,DEFECTS[,OPPORTUNITIES]"),
    # Find out who is making the request.
    actor: Actor = Depends(get_actor),
# The function promises to return an envelope holding the upload result.
) -> Envelope[UploadOut]:
    # Start of the description text; it explains the file is saved whole or not at all and old records are never replaced.
    """Saves inspection counts (the records behind the P, NP, C, U, Laney, Z and exact-limits charts). Whole file or nothing; records that already exist are
    refused (409), never replaced."""
    # Read the maximum number of rows allowed per file.
    max_rows = appconfig.get_max_rows()
    # Read the whole uploaded file as raw bytes.
    raw = await file.read()
    # If the file has no bytes, do the next line.
    if not raw:
        # Refuse the upload because the file is empty.
        raise InvalidInput("the file is empty")
    # Parse the inspections CSV on a worker thread.
    frame = await executor.run_light(parse_inspections_csv, raw, max_rows)
    # Save the parsed inspections into the database.
    res = await repo.upload_inspections(frame)
    # Write an audit record for this upload.
    await audit(actor, "INSPECTIONS_UPLOAD", "INSPECTIONS", None, {"rows_loaded": res.rows_loaded, "parameters": res.parameters}, res.query_id)
    # Build the answer object with the row count, the parameters and the time range.
    data = UploadOut(rows_loaded=res.rows_loaded, parameters=[UploadedParameterOut(**p) for p in res.parameters], from_=res.first_ts, to=res.last_ts)
    # Return the answer wrapped in the standard envelope.
    return Envelope(data=data, meta=build_meta(res.query_id))


# Create the group of routes for event records, starting at /api/v1/events.
events_router = APIRouter(prefix="/api/v1/events", tags=["events"], responses=ERROR_RESPONSES)
# Create the group of routes for defect records, starting at /api/v1/defects.
defects_router = APIRouter(prefix="/api/v1/defects", tags=["inspections"], responses=ERROR_RESPONSES)


# Define a small helper that turns a save result into the standard answer.
def _records_answer(res) -> Envelope[RecordsUploadOut]:
    # Build and return the envelope with the number of rows, the items and the time range.
    return Envelope(data=RecordsUploadOut(rows_loaded=res.rows_loaded, items=res.items, from_=res.first_ts, to=res.last_ts), meta=build_meta(res.query_id))


# Register a POST route at /csv for uploading events.
@events_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
# Define the function that handles the events file upload.
async def upload_events_csv(
    # The uploaded file; the description lists the required columns.
    file: UploadFile = File(description="CSV with header MACHINE_ID,EVENT_TYPE,STARTED_AT[,ENDED_AT,NOTE]"),
    # Find out who is making the request.
    actor: Actor = Depends(get_actor),
# The function promises to return an envelope with the records result.
) -> Envelope[RecordsUploadOut]:
    # Description text: events feed the G, T and CCC charts; the file is saved whole and an existing record refuses the file.
    """Saves event records (the records behind the G, T and CCC charts). Whole file or nothing; a record that exists already refuses the file (409)."""
    # Read the whole uploaded file as raw bytes.
    raw = await file.read()
    # If the file has no bytes, do the next line.
    if not raw:
        # Refuse the upload because the file is empty.
        raise InvalidInput("the file is empty")
    # Parse the events CSV on a worker thread, using the row limit from the settings.
    frame = await executor.run_light(parse_events_csv, raw, appconfig.get_max_rows())
    # Save the parsed events into the database.
    res = await repo.upload_events(frame)
    # Write an audit record for this upload.
    await audit(actor, "EVENTS_UPLOAD", "EVENTS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    # Return the standard answer built by the helper above.
    return _records_answer(res)


# Register a POST route at /csv for uploading defects.
@defects_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
# Define the function that handles the defects file upload.
async def upload_defects_csv(
    # The uploaded file; the description lists the required columns.
    file: UploadFile = File(description="CSV with header MACHINE_ID,TAG,TS,DEFECT_CLASS,DEFECT_COUNT,WEIGHT"),
    # Find out who is making the request.
    actor: Actor = Depends(get_actor),
# The function promises to return an envelope with the records result.
) -> Envelope[RecordsUploadOut]:
    # Description text: it saves defect classes and counts for inspections that already exist.
    """Saves defect classes and per-class defect counts of inspections that exist already (the records behind the Demerit and Pareto charts). Whole file or
    nothing; counts that exist already refuse the file (409)."""
    # Read the whole uploaded file as raw bytes.
    raw = await file.read()
    # If the file has no bytes, do the next line.
    if not raw:
        # Refuse the upload because the file is empty.
        raise InvalidInput("the file is empty")
    # Parse the defects CSV on a worker thread.
    frame = await executor.run_light(parse_defects_csv, raw, appconfig.get_max_rows())
    # Save the parsed defects into the database.
    res = await repo.upload_defects(frame)
    # Write an audit record for this upload.
    await audit(actor, "DEFECTS_UPLOAD", "DEFECTS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    # Return the standard answer built by the helper above.
    return _records_answer(res)


# Create the group of routes for combined defect files, starting at /api/v1/defect-records.
records_router = APIRouter(prefix="/api/v1/defect-records", tags=["inspections"], responses=ERROR_RESPONSES)


# Register a POST route at /csv for uploading the combined defect file.
@records_router.post("/csv", response_model=Envelope[RecordsUploadOut], status_code=201)
# Define the function that handles the combined defect file upload.
async def upload_defect_records_csv(
    # The uploaded file; each row says whether it is an inspection, an event or a defect.
    file: UploadFile = File(description="CSV with the column RECORD_TYPE (INSPECTION, EVENT or DEFECT) and the columns of each kind"),
    # Find out who is making the request.
    actor: Actor = Depends(get_actor),
# The function promises to return an envelope with the records result.
) -> Envelope[RecordsUploadOut]:
    # Description text: one file holds all three kinds of records and is saved in one transaction (all or nothing).
    """The defect file: inspection counts, event records and defect classes with counts in ONE file, saved in ONE transaction (all or nothing). Records that
    exist already refuse the whole file (409); nothing is replaced."""
    # Read the whole uploaded file as raw bytes.
    raw = await file.read()
    # If the file has no bytes, do the next line.
    if not raw:
        # Refuse the upload because the file is empty.
        raise InvalidInput("the file is empty")
    # Parse the file and split it into inspections, events and defects.
    parts = await executor.run_light(parse_defect_records_csv, raw, appconfig.get_max_rows())
    # Save all three parts together in one database transaction.
    res = await repo.upload_defect_records(parts["inspections"], parts["events"], parts["defects"])
    # Write an audit record for this upload.
    await audit(actor, "DEFECT_RECORDS_UPLOAD", "DEFECT_RECORDS", None, {"rows_loaded": res.rows_loaded, "items": res.items}, res.query_id)
    # Return the standard answer built by the helper above.
    return _records_answer(res)
