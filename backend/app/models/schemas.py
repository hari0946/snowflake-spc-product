from datetime import datetime, timezone
from typing import Annotated, Generic, TypeVar

from pydantic import AfterValidator, BaseModel, Field, PlainSerializer

T = TypeVar("T")


def to_utc(d: datetime) -> datetime:
    """Naive datetimes are taken as UTC (Snowflake TIMESTAMP_NTZ holds UTC)."""
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


def _iso_z(d: datetime) -> str:
    return to_utc(d).isoformat(timespec="microseconds").replace("+00:00", "Z")


UtcDatetime = Annotated[datetime, AfterValidator(to_utc), PlainSerializer(_iso_z, return_type=str)]


class Meta(BaseModel):
    n_used: int
    n_excluded: int
    n_null: int
    constants_version: str | None
    computed_at: UtcDatetime
    query_id: str  # Snowflake query id (cursor.sfqid) of the last query run for this response


class MetaSeeded(Meta):
    seed: int | None = None            # the permutation seed of a seeded test, so the p-value can be reproduced


class ErrorBody(BaseModel):
    code: str
    detail: str


class InsufficientDataBody(ErrorBody):
    n_found: int
    n_required: int


class WindowTooLargeBody(ErrorBody):
    max_rows: int


class Envelope(BaseModel, Generic[T]):
    data: T
    meta: Meta


class ReadingIn(BaseModel):
    sensor_id: str = Field(min_length=1, max_length=128)
    measured_at: UtcDatetime
    value: float
    subgroup_id: str | None = Field(default=None, max_length=128)


class ReadingsBatchIn(BaseModel):
    readings: list[ReadingIn] = Field(min_length=1, max_length=10_000)


class ReadingsBatchOut(BaseModel):
    ingested: int


class ReadingOut(BaseModel):
    reading_id: int
    sensor_id: str
    measured_at: UtcDatetime
    value: float
    subgroup_id: str | None
    ingested_at: UtcDatetime


class HealthOut(BaseModel):
    status: str
