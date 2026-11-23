"""Local-development settings only. Inside SPCS, app/db/repo.py reads os.environ directly."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # SNOWFLAKE_DATABASE / SNOWFLAKE_SCHEMA from .env are deliberately ignored locally so a
    # local run can never target a pre-existing database. Local target is SPC_DATABASE/SPC_SCHEMA.
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    snowflake_account: str
    snowflake_user: str
    snowflake_password: str | None = None
    snowflake_private_key_path: str | None = None
    snowflake_private_key_passphrase: str | None = None
    snowflake_warehouse: str | None = None
    snowflake_role: str | None = None

    spc_database: str = "SPC_APP"
    spc_schema: str = "CORE"

    db_pool_size: int = 4
    db_conn_max_age_seconds: int = 900


@lru_cache
def get_settings() -> Settings:
    return Settings()
