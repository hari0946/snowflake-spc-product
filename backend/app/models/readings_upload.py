from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas import UtcDatetime


class UploadedParameterOut(BaseModel):
    param_id: int
    machine_id: str
    tag: str


class UploadOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    rows_loaded: int
    parameters: list[UploadedParameterOut]
    from_: UtcDatetime = Field(alias="from")   # earliest TS in the file
    to: UtcDatetime                            # latest TS in the file


class RecordsUploadOut(BaseModel):
    """The answer of the event records and defect counts uploads."""
    model_config = ConfigDict(populate_by_name=True)

    rows_loaded: int
    items: list[str]                           # the machine / event type pairs, or the inspection / class pairs, that the file holds
    from_: UtcDatetime = Field(alias="from")
    to: UtcDatetime
