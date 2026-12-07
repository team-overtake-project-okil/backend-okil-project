from pathlib import Path

from pydantic import PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DEBUG_ENABLED: bool = False
    DEBUG_USER: str = ''
    DEBUG_PASSWORD: str = ''
    DEBUG_REQUIRE_HTTPS: bool = True
    DEBUG_ALLOW_LOCAL_HTTP: bool = False
    DB_URL: str 
    DB_INIT_ON_STARTUP: bool = True
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    CHAT_SESSION_TTL_SECONDS: PositiveInt = 1800
    CHAT_PRELOAD_AI: bool = False
    SERPAPI_KEYS: str = ""
    GEOAPIFY_API_KEY: SecretStr = SecretStr("")
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    CLOUDFLARE_ACCOUNT_ID: str = ""
    CLOUDFLARE_API_TOKEN: SecretStr = SecretStr("")
    EMBEDDING_API_TIMEOUT_SECONDS: PositiveFloat = 10.0
    EXTERNAL_TRANSPORT_ENABLED: bool = True
    TRAVELTIME_API_KEY: str = ""
    TRAVELTIME_APP_ID: str = ""
    TRAVELTIME_TIME_CONSTANT_SECONDS: int = 1500
    TRAVELTIME_BUS_FULL_SCORE_SECONDS: PositiveInt = 1800
    TRAVELTIME_CAR_FULL_SCORE_SECONDS: PositiveInt = 1200
    TRAVELTIME_MAX_SEARCH_SECONDS: int = 14400
    EXTERNAL_TRANSPORT_ENABLED: bool = True
    @property
    def DATABASE_URL_asyncpg(self):
        url = self.DB_URL
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
            
        if "?" in url:
            url = url.split("?")[0]
            
        return url

    model_config = SettingsConfigDict(
        env_file=(Path(__file__).resolve().parents[1] / ".env", ".env"),
        extra="ignore",
    )

settings = Settings()
