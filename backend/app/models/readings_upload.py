# Import the base class for data shapes, ConfigDict and Field.
from pydantic import BaseModel, ConfigDict, Field

# Import the shape of a UTC date and time.
from app.models.schemas import UtcDatetime


# Define the shape of one parameter in an upload answer.
class UploadedParameterOut(BaseModel):
    # The parameter number.
    param_id: int
    # The machine name.
    machine_id: str
    # The tag name.
    tag: str


# Define the shape of the answer of a readings upload.
class UploadOut(BaseModel):
    # Allow filling the field by its python name or by its alias.
    model_config = ConfigDict(populate_by_name=True)

    # How many rows were saved.
    rows_loaded: int
    # The parameters found in the file.
    parameters: list[UploadedParameterOut]
    # The earliest time in the file; the name in the answer is "from".
    from_: UtcDatetime = Field(alias="from")   # earliest TS in the file
    # The latest time in the file.
    to: UtcDatetime                            # latest TS in the file


# Define the shape of the answer of the event and defect uploads.
class RecordsUploadOut(BaseModel):
    # A description of the answer.
    """The answer of the event records and defect counts uploads."""
    # Allow filling the field by its python name or by its alias.
    model_config = ConfigDict(populate_by_name=True)

    # How many rows were saved.
    rows_loaded: int
    # The list of the machine and event pairs or inspection and class pairs in the file.
    items: list[str]                           # the machine / event type pairs, or the inspection / class pairs, that the file holds
    # The earliest time in the file.
    from_: UtcDatetime = Field(alias="from")
    # The latest time in the file.
    to: UtcDatetime
