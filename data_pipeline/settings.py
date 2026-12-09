"""Runtime configuration shared by every package (pydantic-settings, reads .env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "data" / "cache"
CHECKPOINT_DIR = REPO_ROOT / "ml_core" / "checkpoints"

# Bengaluru bounding boxes (south, north, west, east)
BENGALURU_WEATHER_BBOX = (12.83, 13.14, 77.46, 77.75)
GRAPH_PRESETS: dict[str, tuple[float, float, float, float]] = {
    "dev": (12.95, 13.00, 77.57, 77.62),
    "city": (12.88, 13.06, 77.52, 77.70),
    "bengaluru": (12.77, 13.14, 77.46, 77.78),       # full BBMP + periphery incl. Jigani (~41 x 35 km)
}
MAIN_ROADS_FILTER = ('["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|'
                     'secondary|secondary_link|tertiary|tertiary_link"]')
# OSMnx custom_filter per preset (None → every drivable road)
GRAPH_FILTERS: dict[str, str | None] = {"dev": None, "city": None, "bengaluru": MAIN_ROADS_FILTER}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    data_gov_in_api_key: str = ""
    openaq_api_key: str = ""
    mapbox_token: str = ""
    # Optional: Gemini rephrases the "Why this AQI?" facts (server-side only; empty → rule-based text)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    use_local_dev_db: bool = True
    db_url: str = "postgresql+psycopg://vayu:vayu@localhost:5432/bengaluru_aqi"
    redis_url: str = "redis://localhost:6379/0"
    local_db_path: str = "data/cache/bengaluru_aqi.sqlite3"

    graph_preset: str = "dev"
    refresh_interval_minutes: int = 15
    enable_live_fetch: bool = True
    http_timeout_s: float = 20.0

    @property
    def database_url(self) -> str:
        if self.use_local_dev_db:
            p = Path(self.local_db_path)
            if not p.is_absolute():
                p = REPO_ROOT / p
            p.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite+aiosqlite:///{p}"
        return self.db_url

    @property
    def graph_cache_path(self) -> Path:
        return CACHE_DIR / f"bengaluru_static_graph_{self.graph_preset}.pt"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
