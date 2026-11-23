from fastapi import APIRouter

from app.db import repo
from app.errors import ParameterNotFound
from app.meta import build_meta
from app.models.charts import ParameterOut
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES

router = APIRouter(prefix="/api/v1/parameters", tags=["parameters"], responses=ERROR_RESPONSES)


def parameter_out(row: dict) -> ParameterOut:
    return ParameterOut(
        param_id=int(row["PARAM_ID"]), machine_id=row["MACHINE_ID"], tag=row["TAG"], uom=row["UOM"],
        lsl=row["LSL"], usl=row["USL"], target=row["TARGET"], resolution=row["RESOLUTION"],
        is_one_sided=row["IS_ONE_SIDED"],
    )


@router.get("/{param_id}", response_model=Envelope[ParameterOut])
async def get_parameter(param_id: int) -> Envelope[ParameterOut]:
    res = await repo.fetch_parameter(param_id)
    if res.row is None:
        raise ParameterNotFound(param_id)
    return Envelope(data=parameter_out(res.row), meta=build_meta(res.query_id))
