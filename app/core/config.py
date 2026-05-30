from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    app_name: str = "Portfolio Optimization API"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", alias="ENVIRONMENT")
    data_file: Path = Field(default=Path("data/Data.xlsx"), alias="DATA_FILE")
    risk_free_rate: float = Field(default=0.0, alias="RISK_FREE_RATE")
    trading_days: int = Field(default=252, alias="TRADING_DAYS")
    cache_ttl_seconds: int = Field(default=300, alias="CACHE_TTL_SECONDS")


@lru_cache
def get_settings() -> Settings:
    return Settings()

