import os

# Unit tests never touch the database; these only satisfy Settings validation.
os.environ.setdefault("SNOWFLAKE_ACCOUNT", "x")
os.environ.setdefault("SNOWFLAKE_USER", "x")
os.environ.setdefault("SNOWFLAKE_PASSWORD", "x")
os.environ.setdefault("SNOWFLAKE_WAREHOUSE", "x")

import pytest
import snowflake.connector


@pytest.fixture(autouse=True)
def _no_database(monkeypatch):
    """Fail loudly if any unit test tries to open a real Snowflake connection."""

    def _blocked(*a, **k):
        raise AssertionError("unit tests must not touch the database")

    monkeypatch.setattr(snowflake.connector, "connect", _blocked)


@pytest.fixture(autouse=True)
def _audit_stub(monkeypatch):
    """Write routes append to AUDIT_LOG; tests that do not use FakeRepo get a recording no-op (FakeRepo replaces it with its own)."""
    from app.db import repo

    async def _record(**kw):
        return repo.DictResult({"audited": True}, "q-audit")

    monkeypatch.setattr(repo, "insert_audit", _record)


@pytest.fixture(autouse=True)
def _guards_off_by_default(monkeypatch):
    """The logic-sheet guards (freeze minimums, exclusion share, stream check at creation) are on in production; the older tests use tiny baselines, so they
    start with the guards off. Tests of the guards switch them on in APP_CONFIG."""
    from app import appconfig
    for k in ("FREEZE_GUARDS", "EXCLUSION_GUARDS", "STREAM_GUARDS", "AUTH_REQUIRED"):
        monkeypatch.setitem(appconfig.FLAG_DEFAULTS, k, False)
