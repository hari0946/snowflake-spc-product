"""Create account, log in, log out. The REAL SQL of app.db.repo runs on an in-memory SQLite database (tests/sqlite_snowflake.py): this does not verify Snowflake."""
import hashlib

import pytest

from app import appconfig, auth_session as sess
from tests.test_stability_read_only import FROM, TO, _page, plant      # noqa: F401  (plant is a fixture)

PASSWORD = "a long enough password"
NEW = {"name": "Test Person", "email": "Test.Person@Example.com", "password": PASSWORD}
EVENT = {"machine_id": "M1", "event_type": "TOOL_CHANGE", "started_at": "2026-01-01T00:30:00Z", "reason": "a reason that is long enough"}


@pytest.fixture
def on(monkeypatch):
    """Login switched ON (the tests switch it off by default) and a clean memory of logins and wrong passwords."""
    monkeypatch.setitem(appconfig.FLAG_DEFAULTS, "AUTH_REQUIRED", True)
    sess._cache.clear()
    sess._failures.clear()


def register(client, **over):
    return client.post("/api/v1/auth/register", json={**NEW, **over})


def test_every_data_route_refuses_a_visitor_but_the_health_check_and_the_account_routes_answer(plant, on):
    db, client, _ = plant
    assert client.get("/health").status_code == 200
    for method, path in (("get", "/api/v1/parameters"), ("get", "/api/v1/charts"), ("get", "/api/v1/signals?line_id=M1"), ("post", "/api/v1/events"), ("post", "/api/v1/readings/csv"),
                         ("get", "/api/v1/charts/preview/series?param_id=1&chart_type=I_MR&from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z&machine_id=M1")):
        r = getattr(client, method)(path)
        assert r.status_code == 401 and r.json()["code"] == "UNAUTHENTICATED", (path, r.status_code)
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": "x"}).status_code == 401      # the route itself answers: it is not blocked


def test_create_account_logs_in_and_saves_no_password_and_no_token(plant, on):
    db, client, _ = plant
    before = db.snapshot()
    r = register(client)
    assert r.status_code == 201, r.text
    assert r.json()["data"] == {"email": "test.person@example.com", "name": "Test Person"}
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Max-Age" not in cookie           # forgotten when the browser closes: the person did not ask to be remembered
    token = client.cookies.get(sess.COOKIE)
    assert client.get("/api/v1/parameters").status_code == 200
    assert client.get("/api/v1/auth/me").json()["data"]["email"] == "test.person@example.com"
    user, = db.rows("APP_USER")
    assert user["PASSWORD_HASH"].startswith("scrypt$") and PASSWORD not in user["PASSWORD_HASH"] and user["EMAIL"] == "test.person@example.com"
    session, = db.rows("APP_SESSION")
    assert session["TOKEN_HASH"] == hashlib.sha256(token.encode()).hexdigest() and token not in str(db.rows("APP_SESSION"))
    after = db.snapshot()
    changed = {t for t in after if after[t] != before[t]}
    assert changed == {"APP_USER", "APP_SESSION", "AUDIT_LOG"}                                                      # nothing else is touched
    assert [a["ACTION"] for a in db.rows("AUDIT_LOG")] == ["ACCOUNT_CREATED"] and db.rows("AUDIT_LOG")[0]["ACTOR"] == "test.person@example.com"


@pytest.mark.parametrize("over, status, fragment", [({"password": "too short"}, 400, ""), ({"email": "not an email"}, 400, "email"), ({"name": "   "}, 400, "name"),
                                                    ({"password": "x" * 201}, 400, "")])
def test_a_bad_form_is_refused_and_saves_nothing(plant, on, over, status, fragment):
    db, client, _ = plant
    r = register(client, **over)
    assert r.status_code == status and fragment in r.json()["detail"].lower(), r.text
    assert db.rows("APP_USER") == [] and db.rows("APP_SESSION") == []


def test_one_email_has_one_account_whatever_its_letter_case(plant, on):
    db, client, _ = plant
    assert register(client).status_code == 201
    r = register(client, email="TEST.PERSON@example.COM")
    assert r.status_code == 409 and r.json()["code"] == "ACCOUNT_EXISTS"
    assert len(db.rows("APP_USER")) == 1


def test_log_in_needs_the_right_password_and_does_not_say_which_part_was_wrong(plant, on):
    db, client, _ = plant
    register(client)
    client.post("/api/v1/auth/logout")
    wrong = client.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": "not the password"})
    unknown = client.post("/api/v1/auth/login", json={"email": "nobody@example.com", "password": PASSWORD})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json()["detail"] == unknown.json()["detail"]
    assert client.get("/api/v1/parameters").status_code == 401
    ok = client.post("/api/v1/auth/login", json={"email": " TEST.person@example.com ", "password": PASSWORD})
    assert ok.status_code == 200 and client.get("/api/v1/parameters").status_code == 200
    assert [a["ACTION"] for a in db.rows("AUDIT_LOG")] == ["ACCOUNT_CREATED", "LOGOUT", "LOGIN"]


def test_five_wrong_passwords_lock_the_email_even_for_the_right_password(plant, on):
    db, client, _ = plant
    register(client)
    client.post("/api/v1/auth/logout")
    for _ in range(5):
        assert client.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": "wrong"}).status_code == 401
    r = client.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": PASSWORD})
    assert r.status_code == 429 and r.json()["code"] == "TOO_MANY_ATTEMPTS"
    assert client.get("/api/v1/parameters").status_code == 401


def test_log_out_ends_that_login_and_the_old_token_is_dead(plant, on):
    db, client, _ = plant
    register(client)
    token = client.cookies.get(sess.COOKIE)
    assert client.post("/api/v1/auth/logout").json()["data"] == {"logged_out": True}
    assert db.rows("APP_SESSION") == []
    assert client.get("/api/v1/parameters").status_code == 401
    assert client.get("/api/v1/parameters", headers={"Cookie": f"{sess.COOKIE}={token}"}).status_code == 401           # a copied token no longer works
    assert client.post("/api/v1/auth/logout").status_code == 200                                                       # safe to repeat


def test_logging_out_ends_only_this_login(plant, on):
    db, client, _ = plant
    register(client)
    first = client.cookies.get(sess.COOKIE)
    client.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": PASSWORD})
    assert len(db.rows("APP_SESSION")) == 2
    client.post("/api/v1/auth/logout")
    assert len(db.rows("APP_SESSION")) == 1
    assert client.get("/api/v1/parameters", headers={"Cookie": f"{sess.COOKIE}={first}"}).status_code == 200


def test_a_login_that_has_run_out_is_refused(plant, on):
    db, client, _ = plant
    register(client)
    db.conn.execute("UPDATE APP_SESSION SET EXPIRES_AT = '2000-01-01 00:00:00.000000'")
    sess._cache.clear()
    assert client.get("/api/v1/parameters").status_code == 401


def test_keep_me_logged_in_lasts_30_days_and_otherwise_12_hours(plant, on):
    db, client, _ = plant
    r = register(client, remember=True)
    assert "Max-Age=2592000" in r.headers["set-cookie"]
    rows = db.rows("APP_SESSION")
    import pandas as pd
    span = pd.Timestamp(rows[0]["EXPIRES_AT"]) - pd.Timestamp(rows[0]["CREATED_AT"])
    assert span == pd.Timedelta(days=30)
    client.post("/api/v1/auth/logout")
    client.post("/api/v1/auth/login", json={"email": "test.person@example.com", "password": PASSWORD})
    row = db.rows("APP_SESSION")[0]
    assert pd.Timestamp(row["EXPIRES_AT"]) - pd.Timestamp(row["CREATED_AT"]) == pd.Timedelta(hours=12)


def test_the_account_is_the_identity_not_a_header(plant, on):
    db, client, _ = plant
    register(client)
    r = client.post("/api/v1/events", json=EVENT, headers={"X-User": "somebody else", "X-Role": "viewer"})         # a made-up name and role count for nothing
    assert r.status_code == 201, r.text
    recorded = [a for a in db.rows("AUDIT_LOG") if a["ACTION"] == "EVENT_RECORDED"]
    assert recorded and recorded[0]["ACTOR"] == "test.person@example.com"
    assert client.post("/api/v1/events", json=EVENT).status_code == 201                                           # and no header is needed


def test_without_a_login_the_old_headers_are_not_enough_either(plant, on):
    db, client, _ = plant
    assert client.post("/api/v1/events", json=EVENT, headers={"X-User": "alice", "X-Role": "quality_engineer"}).status_code == 401


def test_the_statistics_page_still_works_for_a_signed_in_person(plant, on):
    """The page asks the app for 40 results in one request; the app calls its own routes for them, and those calls need no second login."""
    db, client, _ = plant
    assert client.get("/api/v1/parameters").status_code == 401
    assert client.get("/api/v1/parameters/2000/page-statistics", params={"group": "quick", "from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1", "subgroup_size": 5}).status_code == 401
    register(client)
    answers = _page(client, 2000, "P1", FROM, TO, 5)
    assert answers["list"].status_code == 200
    assert [k for k, r in answers.items() if r.status_code in (401, 403)] == []


def test_login_switched_off_leaves_the_old_behaviour(plant, monkeypatch):
    db, client, _ = plant
    monkeypatch.setitem(appconfig.FLAG_DEFAULTS, "AUTH_REQUIRED", False)
    assert client.get("/api/v1/parameters").status_code == 200
    assert client.post("/api/v1/events", json=EVENT).status_code == 401                                          # the header stand-in as before
