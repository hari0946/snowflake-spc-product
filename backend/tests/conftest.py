import os

# Unit tests never touch the database; these only satisfy Settings validation.
os.environ.setdefault("SNOWFLAKE_ACCOUNT", "x")
os.environ.setdefault("SNOWFLAKE_USER", "x")
os.environ.setdefault("SNOWFLAKE_PASSWORD", "x")
os.environ.setdefault("SNOWFLAKE_WAREHOUSE", "x")

import pytest
import snowflake.connector


@pytest.fixture
def _setup_patch():
    """A patcher of its own for the setup below: a test that calls monkeypatch.undo() removes only its own patches, never the database block."""
    with pytest.MonkeyPatch.context() as mp:
        yield mp


@pytest.fixture(autouse=True)
def _no_database(_setup_patch):
    """Fail loudly if any unit test tries to open a real Snowflake connection."""

    def _blocked(*a, **k):
        raise AssertionError("unit tests must not touch the database")

    _setup_patch.setattr(snowflake.connector, "connect", _blocked)


@pytest.fixture(autouse=True)
def _audit_stub(_setup_patch):
    """Write routes append to AUDIT_LOG; tests that do not use FakeRepo get a recording no-op (FakeRepo replaces it with its own)."""
    from app.db import repo

    async def _record(**kw):
        return repo.DictResult({"audited": True}, "q-audit")

    _setup_patch.setattr(repo, "insert_audit", _record)


@pytest.fixture(autouse=True)
def _guards_off_by_default(_setup_patch):
    """The logic-sheet guards (freeze minimums, exclusion share, stream check at creation) are on in production; the older tests use tiny baselines, so they
    start with the guards off. Tests of the guards switch them on in APP_CONFIG."""
    from app import appconfig
    for k in ("FREEZE_GUARDS", "EXCLUSION_GUARDS", "STREAM_GUARDS", "AUTH_REQUIRED"):
        _setup_patch.setitem(appconfig.FLAG_DEFAULTS, k, False)
