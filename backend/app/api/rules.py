# Import APIRouter and Depends, the tool for rules that run before a route.
from fastapi import APIRouter, Depends

# Import the helpers that record who did what in the audit trail.
from app.audit import Actor, audit, get_actor
# Import the helper that builds the meta information.
from app.meta import build_meta
# Import the shapes of the rules requests and answers, as "M".
from app.models import rules as M
# Import the answer wrapper.
from app.models.schemas import Envelope
# Import the list of error answers for the documentation.
from app.responses import ERROR_RESPONSES
# Import the service that handles the rules, as "svc".
from app.services import rules as svc

# Create a router for the rules addresses, with error answers documented.
router = APIRouter(prefix="/api/v1", tags=["rules"], responses=ERROR_RESPONSES)


# Make a GET route at /rules that gives the catalogue of rules.
@router.get("/rules", response_model=Envelope[M.RuleCatalogueOut])
# Define the function that runs when someone asks for the catalogue.
async def get_rules():
    # A description of what the catalogue holds.
    """Every rule code with its name, family and false-alarm probability per window, and the rule sets."""
    # Return the catalogue and its meta information.
    return Envelope(data=M.RuleCatalogueOut(**svc.catalogue()), meta=build_meta("catalogue", None))


# Make a PUT route that changes the rules of one chart.
@router.put("/charts/{chart_id}/rules", response_model=Envelope[M.ChartRulesOut])
# Define the function that changes the rules; it receives the chart number, the new rules and the actor.
async def put_chart_rules(chart_id: int, body: M.ChartRulesIn, actor: Actor = Depends(get_actor)):
    # A description of the route and its 409 answer.
    """Choose the chart's rule set (or a CUSTOM list). Returns the combined in-control ARL; 409 CONFIRM_FALSE_ALARM_RATE when it is below
    APP_CONFIG.FALSE_ALARM_ARL0_MIN (default 100) and acknowledge_false_alarm_rate is not true."""
    # Ask the service to save the new rules.
    out = await svc.put_rules(chart_id, body)
    # Write an audit trail entry about the change of rule set.
    await audit(actor, "RULE_SET_CHANGE", "CHART", chart_id, {"rule_set": body.rule_set, "rules": out.data["rules"], "arl0": out.data["arl0"],
                                                              # Include the rules, the combined run length and whether the person accepted the false alarm rate.
                                                              "acknowledged_false_alarm_rate": body.acknowledge_false_alarm_rate}, out.query_id)
    # Return the result and its meta information.
    return Envelope(data=M.ChartRulesOut(**out.data), meta=build_meta(out.query_id, None))
