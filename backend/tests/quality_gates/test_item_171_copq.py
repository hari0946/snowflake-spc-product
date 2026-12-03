"""Quality gates for item [171] Cost of poor quality."""
import pytest

from app.spc.supporting import cost_of_poor_quality as cq

E = [{"period": "2026-01", "category": c, "amount": a, "currency": "USD"}
     for c, a in (("internal_failure", 12000), ("external_failure", 8000), ("appraisal", 5000), ("prevention", 3000))]


def test_171_1():
    r = cq(E, {"2026-01": 400000})["rows"][0]
    assert r["copq"] == 20000 and r["coq"] == 28000 and r["copq_pct_sales"] == 5.0 and r["coq_pct_sales"] == 7.0


def test_171_2():
    r = cq(E)
    row = r["rows"][0]
    assert row["copq"] == 20000 and row["copq"] != 28000 and row["coq"] == 28000          # the source labels 28,000 as COPQ; here it is COQ
    assert "COPQ = internal failure + external failure;" in r["copq_definition"]


def test_171_3():
    row = cq(E)["rows"][0]
    assert row["coq"] == row["prevention"] + row["appraisal"] + row["internal_failure"] + row["external_failure"]
    assert row["copq"] == row["internal_failure"] + row["external_failure"]
    assert cq(E, includes_appraisal=True)["rows"][0]["copq"] == 25000                       # appraisal inside COPQ only when configured


def test_171_4():
    r = cq([])
    assert r["empty"] is True and r["copq"] == 0.0 and r["coq"] == 0.0 and r["not_recorded"] == ["prevention", "appraisal", "internal_failure", "external_failure"]
    partial = cq([E[0]])["rows"][0]
    assert partial["not_recorded"] == ["prevention", "appraisal", "external_failure"] and partial["external_failure"] == 0.0


def test_171_5():
    r = cq(E, {"2026-01": 250000})["rows"][0]
    assert r["copq_pct_sales"] == pytest.approx(100 * 20000 / 250000) and r["coq_pct_sales"] == pytest.approx(100 * 28000 / 250000)
    assert cq(E)["rows"][0]["copq_pct_sales"] is None
