# Import the os module so the file can set environment variables.
import os

# Unit tests never touch the database; these only satisfy Settings validation.
# Give the Snowflake account setting a dummy value if none exists, only so the settings can load.
os.environ.setdefault("SNOWFLAKE_ACCOUNT", "x")
# Give the Snowflake user setting a dummy value if none exists.
os.environ.setdefault("SNOWFLAKE_USER", "x")
# Give the Snowflake password setting a dummy value if none exists.
os.environ.setdefault("SNOWFLAKE_PASSWORD", "x")
# Give the Snowflake warehouse setting a dummy value if none exists.
os.environ.setdefault("SNOWFLAKE_WAREHOUSE", "x")

# Import pytest, the tool that runs the tests and provides fixtures.
import pytest
# Import the Snowflake connector so tests can block it from opening real connections.
import snowflake.connector


# Mark the next function as a pytest fixture, a helper that tests can ask for.
@pytest.fixture
# Define the fixture that supplies a private patcher.
def _setup_patch():
    # Describe why this patcher exists, so undoing a test's patches never removes the database block.
    """A patcher of its own for the setup below: a test that calls monkeypatch.undo() removes only its own patches, never the database block."""
    # Open a pytest patching session that cleans up its own changes when it ends.
    with pytest.MonkeyPatch.context() as mp:
        # Hand the patcher to whoever asked for this fixture.
        yield mp


# Mark the next fixture as automatic, so every test gets it without asking.
@pytest.fixture(autouse=True)
# Define the fixture that stops tests from using the real database.
def _no_database(_setup_patch):
    # Describe the purpose, which is to fail loudly if a test tries to open a Snowflake connection.
    """Fail loudly if any unit test tries to open a real Snowflake connection."""

    # Define a stand-in function that will replace the real connect function.
    def _blocked(*a, **k):
        # Raise an error with a clear message whenever any test tries to connect.
        raise AssertionError("unit tests must not touch the database")

    # Replace the real Snowflake connect function with the blocking one for the duration of the test.
    _setup_patch.setattr(snowflake.connector, "connect", _blocked)


# Mark the next fixture as automatic for every test.
@pytest.fixture(autouse=True)
# Define the fixture that replaces audit logging with a harmless stub.
def _audit_stub(_setup_patch):
    # Describe why, which is that write routes add audit rows and tests need a no-op version.
    """Write routes append to AUDIT_LOG; tests that do not use FakeRepo get a recording no-op (FakeRepo replaces it with its own)."""
    # Import the repo module, which holds the database functions, only when this fixture runs.
    from app.db import repo

    # Define an async stand-in that accepts any named arguments.
    async def _record(**kw):
        # Return a fake result saying an audit was written, without touching the database.
        return repo.DictResult({"audited": True}, "q-audit")

    # Replace the real audit insert function with the stub for the test.
    _setup_patch.setattr(repo, "insert_audit", _record)


# Mark the next fixture as automatic for every test.
@pytest.fixture(autouse=True)
# Define the fixture that turns the safety guards off by default.
def _guards_off_by_default(_setup_patch):
    # Explain that the guards are on in production but older tests use tiny data, so they start with guards off.
    """The logic-sheet guards (freeze minimums, exclusion share, stream check at creation) are on in production; the older tests use tiny baselines, so they
    start with the guards off. Tests of the guards switch them on in APP_CONFIG."""
    # Import the appconfig module, which holds the app settings and their defaults.
    from app import appconfig
    # Loop over the names of the four settings that are switched off for tests.
    for k in ("FREEZE_GUARDS", "EXCLUSION_GUARDS", "STREAM_GUARDS", "AUTH_REQUIRED"):
        # Set each of these settings to False in the defaults, for the duration of the test.
        _setup_patch.setitem(appconfig.FLAG_DEFAULTS, k, False)
