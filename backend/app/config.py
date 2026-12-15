# A note at the top: these settings are for local development only.
"""Local-development settings only. Inside SPCS, app/db/repo.py reads os.environ directly."""
# Import lru_cache, a tool that remembers a function's answer.
from functools import lru_cache

# Import the settings tools that read values from environment variables and files.
from pydantic_settings import BaseSettings, SettingsConfigDict


# Define the settings class that holds the values read from the environment.
class Settings(BaseSettings):
    # SNOWFLAKE_DATABASE / SNOWFLAKE_SCHEMA from .env are deliberately ignored locally so a
    # local run can never target a pre-existing database. Local target is SPC_DATABASE/SPC_SCHEMA.
    # Say that values are read from a .env file in this folder or the folder above, and unknown values are ignored.
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    # The Snowflake account name.
    snowflake_account: str
    # The Snowflake user name.
    snowflake_user: str
    # The password, which may be missing.
    snowflake_password: str | None = None
    # The path of the private key file, which may be missing.
    snowflake_private_key_path: str | None = None
    # The passphrase of the private key, which may be missing.
    snowflake_private_key_passphrase: str | None = None
    # The warehouse that runs queries, which may be missing.
    snowflake_warehouse: str | None = None
    # The role used, which may be missing.
    snowflake_role: str | None = None

    # The database to use; the default is SPC_APP.
    spc_database: str = "SPC_APP"
    # The schema to use; the default is CORE.
    spc_schema: str = "CORE"

    # How many database connections are kept ready.
    db_pool_size: int = 4
    # How many seconds a connection may live (900).
    db_conn_max_age_seconds: int = 900


# Remember the answer of the next function so the settings are read only once.
@lru_cache
# Define the function that gives the settings.
def get_settings() -> Settings:
    # Return a settings object made from the environment.
    return Settings()
