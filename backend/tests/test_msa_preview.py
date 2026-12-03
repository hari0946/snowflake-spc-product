"""POST /api/v1/msa/studies/preview/{kind}: a gauge result from typed readings. It must save nothing and answer what a stored study with the same readings
answers. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import numpy as np
import pytest

from tests.test_stability_read_only import plant      # noqa: F401  (plant is a fixture)

rng = np.random.default_rng(5)
GRR = [{"part_no": p, "operator_id": o, "trial_no": t, "value": float(round(10 + 0.3 * p + 0.02 * k + rng.normal(0, 0.03), 4))}
       for p in range(1, 11) for k, o in enumerate("ABC") for t in (1, 2)]
BIAS = [{"part_no": 1, "operator_id": "A", "trial_no": t, "value": float(round(10.02 + rng.normal(0, 0.02), 4)), "reference_value": 10.0} for t in range(1, 26)]


def _store(db, study_id, kind, readings):
    db.insert("MSA_STUDY", STUDY_ID=study_id, PARAM_ID=1001, STUDY_TYPE=kind, N_PARTS=10, N_OPERATORS=3, N_TRIALS=2)
    for r in readings:
        db.insert("FACT_MSA_READING", STUDY_ID=study_id, PART_NO=r["part_no"], OPERATOR_ID=r["operator_id"], TRIAL_NO=r["trial_no"], VALUE=r.get("value"),
                  RATING=r.get("rating"), REFERENCE_VALUE=r.get("reference_value"))


@pytest.mark.parametrize("kind,study_type,readings,query", [("grr", "GRR", GRR, {"method": "anova"}), ("grr", "GRR", GRR, {"method": "xbar_r"}), ("bias", "BIAS", BIAS, {})])
def test_a_preview_equals_the_stored_study_and_saves_nothing(plant, kind, study_type, readings, query):
    db, client, _ = plant
    _store(db, 77, study_type, readings)
    stored = client.post(f"/api/v1/msa/studies/77/{kind}", params=query)
    before = db.snapshot()
    db.statements.clear()
    r = client.post(f"/api/v1/msa/studies/preview/{kind}", params=query, json={"param_id": 1001, "study_type": study_type, "readings": readings})
    assert (r.status_code, stored.status_code) == (200, 200), (r.text, stored.text)
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert r.json()["data"] == stored.json()["data"]


def test_a_preview_keeps_the_checks_and_the_temporary_study_does_not_stay(plant):
    db, client, _ = plant
    before = db.snapshot()
    body = {"param_id": 1001, "study_type": "BIAS", "readings": BIAS + BIAS[:1]}
    r = client.post("/api/v1/msa/studies/preview/bias", json=body)
    assert r.status_code == 400 and "duplicate cell" in r.json()["detail"], r.text
    r = client.post("/api/v1/msa/studies/preview/grr", json={"param_id": 1001, "study_type": "BIAS", "readings": BIAS})
    assert r.status_code == 400, r.text
    assert client.post("/api/v1/msa/studies/preview/bias", json={**body, "readings": BIAS}).status_code == 200
    assert client.post("/api/v1/msa/studies/-1/bias").status_code == 404
    assert db.snapshot() == before
