# Import datetime and timezone, the tools for dates and time zones.
from datetime import datetime, timezone
# Import typing tools for annotated types and generic types.
from typing import Annotated, Generic, TypeVar

# Import the data shape tools of pydantic.
from pydantic import AfterValidator, BaseModel, Field, PlainSerializer

# Make a type variable T that stands for any type.
T = TypeVar("T")


# Define the function that turns a date and time into UTC.
def to_utc(d: datetime) -> datetime:
    # A note that a date without a time zone is taken as UTC.
    """Naive datetimes are taken as UTC (Snowflake TIMESTAMP_NTZ holds UTC)."""
    # If there is no time zone, label it UTC; otherwise convert to UTC.
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


# Define the function that writes a date and time as text ending in Z.
def _iso_z(d: datetime) -> str:
    # Convert to UTC and write it with microseconds, replacing +00:00 with Z.
    return to_utc(d).isoformat(timespec="microseconds").replace("+00:00", "Z")


# Define the UTC date and time type: it converts to UTC when read and writes as text.
UtcDatetime = Annotated[datetime, AfterValidator(to_utc), PlainSerializer(_iso_z, return_type=str)]


# Define the shape of the meta information.
class Meta(BaseModel):
    # The number of readings used.
    n_used: int
    # The number of readings excluded.
    n_excluded: int
    # The number of empty readings.
    n_null: int
    # The version of the SPC constants.
    constants_version: str | None
    # The time the answer was computed.
    computed_at: UtcDatetime
    # The Snowflake query id of the last query for this answer.
    query_id: str  # Snowflake query id (cursor.sfqid) of the last query run for this response


# Define the meta shape with a seed.
class MetaSeeded(Meta):
    # The seed used by a seeded test, so its p-value can be repeated.
    seed: int | None = None            # the permutation seed of a seeded test, so the p-value can be reproduced


# Define the shape of an error answer.
class ErrorBody(BaseModel):
    # The error code.
    code: str
    # The error message.
    detail: str


# Define the shape of the error answer for not enough data.
class InsufficientDataBody(ErrorBody):
    # How many readings were found.
    n_found: int
    # How many were needed.
    n_required: int


# Define the shape of the error answer for a window that is too large.
class WindowTooLargeBody(ErrorBody):
    # The most rows that are allowed.
    max_rows: int


# Define the standard wrapper of every answer.
class Envelope(BaseModel, Generic[T]):
    # The data of the answer.
    data: T
    # The meta information.
    meta: Meta


# Define the shape of one reading that is sent in.
class ReadingIn(BaseModel):
    # The sensor, 1 to 128 characters.
    sensor_id: str = Field(min_length=1, max_length=128)
    # The time of the reading.
    measured_at: UtcDatetime
    # The value.
    value: float
    # The optional subgroup, at most 128 characters.
    subgroup_id: str | None = Field(default=None, max_length=128)


# Define the shape of a batch of readings that is sent in.
class ReadingsBatchIn(BaseModel):
    # The list of readings, from 1 to 10,000.
    readings: list[ReadingIn] = Field(min_length=1, max_length=10_000)


# Define the shape of the answer of a batch.
class ReadingsBatchOut(BaseModel):
    # How many readings were saved.
    ingested: int


# Define the shape of one reading that is sent back.
class ReadingOut(BaseModel):
    # The reading number.
    reading_id: int
    # The sensor.
    sensor_id: str
    # The time of the reading.
    measured_at: UtcDatetime
    # The value.
    value: float
    # The subgroup.
    subgroup_id: str | None
    # The time it was saved.
    ingested_at: UtcDatetime


# Define the shape of the health answer.
class HealthOut(BaseModel):
    # The status text.
    status: str
