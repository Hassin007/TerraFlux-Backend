from dotenv import load_dotenv
import os

load_dotenv()

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings:
    def __init__(self):
        self.BASE_DIR: Path = BASE_DIR
        self.FIREBASE_PROJECT_ID = os.getenv("FIREBASE_PROJECT_ID", "").strip()
        self.FIREBASE_ADMIN_CREDENTIALS_JSON = os.getenv("FIREBASE_ADMIN_CREDENTIALS_JSON", "").strip()
        self.FIREBASE_INVITED_EMAILS = frozenset(
            email.strip().casefold()
            for email in os.getenv("FIREBASE_INVITED_EMAILS", "").split(",")
            if email.strip()
        )
        self.MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
        self.MONGODB_DB = os.getenv("MONGODB_DB", "terraflux").strip()
        self.GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
        self.GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
        self.AGENT_MODEL: str = os.getenv("AGENT_MODEL", "gemini-3.5-flash-lite")
        self.AGENT_THINKING_ENABLED: bool = os.getenv("AGENT_THINKING_ENABLED", "true").lower() == "true"
        self.AGENT_THINKING_LEVEL: str = os.getenv("AGENT_THINKING_LEVEL", "medium")
        self.CDS_API_KEY: str = os.getenv("CDS_API_KEY", "")

        # NVIDIA NIM credentials & topic guard settings
        self.NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")
        self.NVIDIA_NIM_BASE_URL: str = os.getenv("NVIDIA_NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
        self.TOPIC_GUARD_MODEL: str = os.getenv("TOPIC_GUARD_MODEL", "nvidia/llama-3.1-nemoguard-8b-topic-control")
        self.TOPIC_GUARD_TIMEOUT: int = 3
        self.TOPIC_GUARD_ENABLED: bool = True

        # Google Earth Engine credentials & configuration
        self.GEE_SERVICE_ACCOUNT_EMAIL: str = os.getenv("GEE_SERVICE_ACCOUNT_EMAIL", "")
        raw_key_path = os.getenv("GEE_SERVICE_ACCOUNT_KEY_PATH", "")
        if raw_key_path and not os.path.isabs(raw_key_path):
            self.GEE_SERVICE_ACCOUNT_KEY_PATH: str = str((BASE_DIR / raw_key_path).resolve())
        else:
            self.GEE_SERVICE_ACCOUNT_KEY_PATH: str = raw_key_path
        self.GEE_SERVICE_ACCOUNT_KEY_JSON: str = os.getenv("GEE_SERVICE_ACCOUNT_KEY_JSON", "")
        self.GEE_PROJECT_ID: str = os.getenv("GEE_PROJECT_ID", "")
        self.GEE_ROUTING_THRESHOLD_YEARS: int = 15
        self.GEE_CACHE_DIR: Path = BASE_DIR / "data" / "cache" / "gee"
        self.GEE_ERA5_COLLECTION: str = "ECMWF/ERA5_LAND/DAILY_AGGR"

        # Open-Meteo (no key needed)
        self.OPEN_METEO_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

        # Nominatim (OpenStreetMap geocoder)
        self.NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
        self.NOMINATIM_HEADERS = {"User-Agent": "ClimateMapAgent/1.0"}

        # GADM boundary base URL
        self.GADM_BASE_URL = "https://gadm.org/data"

        # GeoBoundaries API
        self.GEOBOUNDARIES_URL = "https://www.geoboundaries.org/api/current/gbOpen"

        # Cache settings
        self.CACHE_DIR: Path = BASE_DIR / "data" / "cache"
        self.BOUNDARY_CACHE_TTL = 60 * 60 * 24 * 30   # 30 days (boundaries rarely change)
        self.CLIMATE_CACHE_TTL  = 60 * 60 * 24 * 7    # 7 days

        # Local dataset settings
        self.LOCAL_DATASET_DIRS = {
            0: str(BASE_DIR / "data" / "adm0"),
            1: str(BASE_DIR / "data" / "adm1"),
            2: str(BASE_DIR / "data" / "adm2"),
        }
        self.USE_LOCAL_DATASET_AS_FALLBACK = True
        self.MAX_HIERARCHY_CLIMB = 2

        # ── Climate Grid Settings ─────────────────────────────────────────────────────
        self.CLIMATE_GRID_SIZE_DEFAULT = 4
        self.CLIMATE_GRID_SIZE_MAX = 10
        self.CLIMATE_GRID_MIN_VALID_POINTS = 3

        # Open-Meteo Historical Archive base URL and options
        self.OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
        self.OPEN_METEO_CELL_SELECTION = "land"
        self.OPEN_METEO_MODEL = "era5_seamless"
        self.CLIMATE_BATCH_SIZE_MAX = 100

        # Climate cache TTL in seconds (7 days — matches existing behaviour)
        self.CACHE_TTL_DAYS_CLIMATE = 7

        # ── Agent Figure Generation & Tool Concurrency Settings ───────────────────────
        self.AGENT_FIGURE_TTL_HOURS: float = float(os.getenv("AGENT_FIGURE_TTL_HOURS", 12))
        self.AGENT_GENERATED_DIR: Path = Path(os.getenv("AGENT_GENERATED_DIR", str(BASE_DIR / "data" / "agent_generated")))
        self.COMPARE_REGIONS_MAX_WORKERS: int = int(os.getenv("COMPARE_REGIONS_MAX_WORKERS", 5))

        # ── Security & Deployment Settings ────────────────────────────────────────────
        self.CORS_ORIGINS: list = [
            origin.strip()
            for origin in os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,https://terra-flux-frontend.vercel.app"
            ).split(",")
            if origin.strip()
        ]
        self.CORS_ORIGIN_REGEX: str = os.getenv("CORS_ORIGIN_REGEX", r"^https://.*\.vercel\.app$")

        self.TRUSTED_PROXIES: list = [

            ip.strip()
            for ip in os.getenv(
                "TRUSTED_PROXIES",
                "127.0.0.1,::1,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16"
            ).split(",")
            if ip.strip()
        ]

        # ── Token Quota & Logging Rotation ────────────────────────────────────────────
        self.DAILY_USER_TOKEN_LIMIT: int = int(os.getenv("DAILY_USER_TOKEN_LIMIT", 200_000))
        self.LOG_ROTATION_MAX_BYTES: int = 10 * 1024 * 1024  # 10 MB
        self.LOG_ROTATION_BACKUP_COUNT: int = 5

        # ── Frontend Static Distribution (Production) ────────────────────────────────
        raw_frontend_dist = os.getenv("FRONTEND_DIST_DIR", "")
        if raw_frontend_dist:
            self.FRONTEND_DIST_DIR: Path = Path(raw_frontend_dist).resolve()
        else:
            sibling_dist = (BASE_DIR.parent / "terraflux frontend" / "dist").resolve()
            local_dist = (BASE_DIR / "dist").resolve()
            self.FRONTEND_DIST_DIR: Path = sibling_dist if sibling_dist.exists() else local_dist


settings = Settings()

