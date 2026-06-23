"""
Application Configuration
"""
import os

# Database
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./ice_friction_v2.db"
)

# JWT Authentication
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "ice-friction-platform-secret-key-change-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_MINUTES = 60 * 24 * 7  # 7 days

# AI Service (DeepSeek V4)
# Read API key from apikey.txt file, fallback to env var
def _load_api_key():
    import os as _os
    key_file = _os.path.join(_os.path.dirname(__file__), "apikey.txt")
    if _os.path.isfile(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return _os.getenv("DEEPSEEK_API_KEY", "")

DEEPSEEK_API_KEY = _load_api_key()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# Default physics parameters
DEFAULT_GRAVITY = 9.81  # m/s²
DEFAULT_TEMPERATURE = -5.0  # °C
DEFAULT_LOAD = 50.0  # N
DEFAULT_VELOCITY_MIN = 0.001  # m/s
DEFAULT_VELOCITY_MAX = 0.5  # m/s
DEFAULT_VELOCITY_POINTS = 100
DEFAULT_POROSITY = 5.0  # %
DEFAULT_ROUGHNESS = 1.0  # μm
DEFAULT_SAMPLE_RATE = 50.0  # Hz
DEFAULT_NOISE_LEVEL = 0.02  # 2%

# External tool
SENSOR_TOOL_URL = "https://innophysicslab.cn"

# Upload limits
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
