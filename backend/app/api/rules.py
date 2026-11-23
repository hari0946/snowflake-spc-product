from fastapi import APIRouter, Depends

from app.audit import Actor, audit, get_actor
from app.meta import build_meta
from app.models import rules as M
from app.models.schemas import Envelope
from app.responses import ERROR_RESPONSES
from app.services import rules as svc

router = APIRouter(prefix="/api/v1", tags=["rules"], responses=ERROR_RESPONSES)


@router.get("/rules", response_model=Envelope[M.RuleCatalogueOut])
async def get_rules():
    """Every rule code with its name, family and false-alarm probability per window, and the rule sets."""
    return Envelope(data=M.RuleCatalogueOut(**svc.catalogue()), meta=build_meta("catalogue", None))


@router.put("/charts/{chart_id}/rules", response_model=Envelope[M.ChartRulesOut])
async def put_chart_rules(chart_id: int, body: M.ChartRulesIn, actor: Actor = Depends(get_actor)):
    """Choose the chart's rule set (or a CUSTOM list). Returns the combined in-control ARL; 409 CONFIRM_FALSE_ALARM_RATE when it is below
    APP_CONFIG.FALSE_ALARM_ARL0_MIN (default 100) and acknowledge_false_alarm_rate is not true."""
    out = await svc.put_rules(chart_id, body)
    await audit(actor, "RULE_SET_CHANGE", "CHART", chart_id, {"rule_set": body.rule_set, "rules": out.data["rules"], "arl0": out.data["arl0"],
                                                              "acknowledged_false_alarm_rate": body.acknowledge_false_alarm_rate}, out.query_id)
    return Envelope(data=M.ChartRulesOut(**out.data), meta=build_meta(out.query_id, None))
