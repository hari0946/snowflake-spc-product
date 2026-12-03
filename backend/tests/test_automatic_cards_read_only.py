"""The input cards that "Show results" calculates without any typed value: their requests must save nothing. The list is shared with the frontend, whose test
checks that the page sends exactly these. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import json
from pathlib import Path

from tests.test_stability_read_only import FROM, TO, plant      # noqa: F401  (plant is a fixture; it keeps the real audit insert)

LIST = json.loads((Path(__file__).resolve().parents[2] / "frontend" / "src" / "test" / "page-requests-automatic.json").read_text(encoding="utf-8"))


def _fill(value, values):
    if isinstance(value, dict):
        return {k: _fill(v, values) for k, v in value.items()}
    for key, text in values.items():
        if isinstance(value, str):
            value = value.replace(key, text)
    return value


def test_the_automatic_cards_save_nothing(plant):
    db, client, _ = plant
    before = db.snapshot()
    db.statements.clear()
    answers = {}
    for param in (1001, 2000):
        values = {"{param}": str(param), "{machine}": "M1", "{from}": FROM, "{to}": TO}
        for spec in LIST:
            r = client.request(spec["method"], _fill(spec["path"], values), params=_fill(spec["query"], values), json=_fill(spec["body"], values) if spec["body"] else None)
            assert r.status_code < 500, (spec["card"], r.text)
            answers[(spec["card"], param)] = r
            assert db.snapshot() == before, spec["card"]
    assert answers[("One-sample t-test", 1001)].status_code == 200, answers[("One-sample t-test", 1001)].text      # it really ran on readings
    assert db.statements and all(s.upper().startswith("SELECT ") for s in db.statements), [s for s in db.statements if not s.upper().startswith("SELECT ")][:3]
