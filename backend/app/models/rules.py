# Import Any and Literal, types for any value and for fixed choices.
from typing import Any, Literal

# Import the base class for data shapes, Field and a validator.
from pydantic import BaseModel, Field, model_validator


# Define the shape of one rule in the catalogue.
class RuleInfoOut(BaseModel):
    # The code of the rule.
    rule_code: str
    # The name of the rule.
    name: str
    # The family of the rule.
    family: str
    # The chance of a false alarm per window.
    window_false_alarm_probability: float | None
    # The key used to find the combined run length.
    arl_key: str | None            # key usable in /rule-sets/arl when an exact combined ARL exists
    # The run length in control of the rule on its own.
    arl0: float | None = None      # in-control ARL of the rule on its own (1 / window probability)
    # The least number of points needed for the rule to work.
    min_points: int = 1            # fewer points than this in a limit period: the rule is not evaluable
    # A hint for the person.
    hint: str | None = None


# Define the shape of the catalogue of rules.
class RuleCatalogueOut(BaseModel):
    # The list of rules.
    rules: list[RuleInfoOut]
    # The rule sets and their rules.
    rule_sets: dict[str, list[str]]


# Define the shape of one rule that is switched on.
class RuleIn(BaseModel):
    # The code of the rule.
    rule_code: str
    # Whether the rule is switched on; the default is yes.
    enabled: bool = True
    # Optional settings of the rule.
    params: dict[str, Any] | None = None


# Define the shape of a request that changes the rules of a chart.
class ChartRulesIn(BaseModel):
    # The rule set to use; if only a list is given it is a custom set.
    rule_set: Literal["WE", "NELSON", "AIAG", "WESTGARD", "CUSTOM"] | None = Field(default=None, description="omitted with a rules list = CUSTOM")
    # For a custom set, the list of rules to switch on.
    rules: list[RuleIn | str] | None = Field(default=None, description="CUSTOM only: the rules to enable (rule codes, or objects with params)")
    # Whether the person accepts a high false alarm rate.
    acknowledge_false_alarm_rate: bool = False

    # Mark the next function as a check that runs after the data is read.
    @model_validator(mode="after")
    # Define the function that tidies the values.
    def _normalise(self):
        # If a list of rules was given, do the next line.
        if self.rules is not None:
            # Turn every plain rule code into a rule object.
            self.rules = [RuleIn(rule_code=r) if isinstance(r, str) else r for r in self.rules]
        # If no rule set was given, do the next lines.
        if self.rule_set is None:
            # If there is no list either, do the next line.
            if not self.rules:
                # Raise an error asking for a rule set or a list of rules.
                raise ValueError("give rule_set, or a list of rules (CUSTOM)")
            # Use the custom rule set.
            self.rule_set = "CUSTOM"
        # Return the tidied data.
        return self


# Define the shape of the answer about the rules of a chart.
class ChartRulesOut(BaseModel):
    # The chart number.
    chart_id: int
    # The rule set.
    rule_set: str
    # The rules.
    rules: list[RuleIn]
    # The combined run length in control.
    arl0: float | None                 # combined in-control ARL of the rules that have an exact chain (a bound when others are enabled)
    # Whether that figure is exact.
    arl0_exact: bool
    # The rules that have no exact figure.
    unsupported_rules: list[str]       # enabled rules without an exact combined-ARL chain
    # The lowest run length that is allowed.
    threshold: float
    # Whether the person accepted a low figure.
    acknowledged: bool
    # The number of points to signal after a shift, for several shifts.
    arl1_by_shift: dict[str, float] | None = None          # points to signal after a shift of 0.5 / 1 / 1.5 / 2 sigma (exact Markov chain)
    # The false alarms per month.
    false_alarms_per_month: float | None = None            # at the chart's observed sampling interval
    # The hours to detect a shift.
    hours_to_detect_by_shift: dict[str, float] | None = None
    # The sampling interval in seconds.
    interval_s: float | None = None
    # Whether the figures are approximate because the limits are trial limits.
    arl_approximate: bool = False                          # trial limits: the figures are approximate
    # A suggestion, for example to use EWMA or CUSUM.
    suggestion: str | None = None                          # EWMA / CUSUM instead of stacking rules
