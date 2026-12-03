from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class RuleInfoOut(BaseModel):
    rule_code: str
    name: str
    family: str
    window_false_alarm_probability: float | None
    arl_key: str | None            # key usable in /rule-sets/arl when an exact combined ARL exists
    arl0: float | None = None      # in-control ARL of the rule on its own (1 / window probability)
    min_points: int = 1            # fewer points than this in a limit period: the rule is not evaluable
    hint: str | None = None


class RuleCatalogueOut(BaseModel):
    rules: list[RuleInfoOut]
    rule_sets: dict[str, list[str]]


class RuleIn(BaseModel):
    rule_code: str
    enabled: bool = True
    params: dict[str, Any] | None = None


class ChartRulesIn(BaseModel):
    rule_set: Literal["WE", "NELSON", "AIAG", "WESTGARD", "CUSTOM"] | None = Field(default=None, description="omitted with a rules list = CUSTOM")
    rules: list[RuleIn | str] | None = Field(default=None, description="CUSTOM only: the rules to enable (rule codes, or objects with params)")
    acknowledge_false_alarm_rate: bool = False

    @model_validator(mode="after")
    def _normalise(self):
        if self.rules is not None:
            self.rules = [RuleIn(rule_code=r) if isinstance(r, str) else r for r in self.rules]
        if self.rule_set is None:
            if not self.rules:
                raise ValueError("give rule_set, or a list of rules (CUSTOM)")
            self.rule_set = "CUSTOM"
        return self


class ChartRulesOut(BaseModel):
    chart_id: int
    rule_set: str
    rules: list[RuleIn]
    arl0: float | None                 # combined in-control ARL of the rules that have an exact chain (a bound when others are enabled)
    arl0_exact: bool
    unsupported_rules: list[str]       # enabled rules without an exact combined-ARL chain
    threshold: float
    acknowledged: bool
    arl1_by_shift: dict[str, float] | None = None          # points to signal after a shift of 0.5 / 1 / 1.5 / 2 sigma (exact Markov chain)
    false_alarms_per_month: float | None = None            # at the chart's observed sampling interval
    hours_to_detect_by_shift: dict[str, float] | None = None
    interval_s: float | None = None
    arl_approximate: bool = False                          # trial limits: the figures are approximate
    suggestion: str | None = None                          # EWMA / CUSUM instead of stacking rules
