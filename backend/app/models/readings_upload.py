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
