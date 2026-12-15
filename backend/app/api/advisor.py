# Import APIRouter, the tool that groups related web addresses (routes).
from fastapi import APIRouter

# Import the helper that builds the "meta" part of an answer (counts, time, query id).
from app.meta import build_meta
# Import the shapes of the advice request and the advice answer.
from app.models.advisor import AdviceIn, AdviceOut
# Import the answer wrapper and the time helper.
from app.models.schemas import Envelope, to_utc
# Import the list of error answers that is shown in the documentation.
from app.responses import ERROR_RESPONSES
# Import the service that works out the advice, under the short name "svc".
from app.services import advisor as svc

# Create a router for the chart advisor addresses, with the error answers documented.
router = APIRouter(prefix="/api/v1/chart-advisor", tags=["chart-advisor"], responses=ERROR_RESPONSES)


# Make a POST route at /recommend that answers with the wrapped advice.
@router.post("/recommend", response_model=Envelope[AdviceOut])
# Define the function that runs when someone asks for advice; it receives the request body.
async def recommend(body: AdviceIn) -> Envelope[AdviceOut]:
    # Ask the service for the advice and wait for the answer.
    out = await svc.recommend(body)
    # Return the advice and its meta information in the standard wrapper.
    return Envelope(data=AdviceOut(**out.data), meta=build_meta(out.query_id, out.counts))
