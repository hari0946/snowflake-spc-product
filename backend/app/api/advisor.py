from fastapi import APIRouter

from app.meta import build_meta
from app.models.advisor import AdviceIn, AdviceOut
from app.models.schemas import Envelope, to_utc
from app.responses import ERROR_RESPONSES
from app.services import advisor as svc

router = APIRouter(prefix="/api/v1/chart-advisor", tags=["chart-advisor"], responses=ERROR_RESPONSES)


@router.post("/recommend", response_model=Envelope[AdviceOut])
async def recommend(body: AdviceIn) -> Envelope[AdviceOut]:
    out = await svc.recommend(
        body.subject.param_id, body.subject.kind,
        to_utc(body.window.from_).replace(tzinfo=None), to_utc(body.window.to).replace(tzinfo=None), body.intent,
    )
    return Envelope(data=AdviceOut(**out.data), meta=build_meta(out.query_id, out.counts))
