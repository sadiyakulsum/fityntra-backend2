from pydantic_settings import BaseSettings
from typing import List
from pathlib import Path
from functools import lru_cache


class Settings(BaseSettings):
    app_name: str = "Fityntra"
    app_version: str = "1.0.0"
    debug: bool = False

    # Secure Origins list (defaults to local only if not provided in .env)
    cors_origins: List[str] = ["http://localhost", "http://localhost:3000", "http://127.0.0.1:3000"]
    
    # ML directory baseline
    ml_models_dir: Path = Path("./app/ml_models")

    # Database
    database_url: str = "sqlite:///./data/fityntra.db"

    # Supabase (production)
    supabase_url: str = ""
    supabase_key: str = ""

    # Auth
    secret_key: str = "changeme"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # REHA Coach (Groq LLM)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    max_history_turns: int = 20

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
