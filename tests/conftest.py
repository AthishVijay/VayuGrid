import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Tests are hermetic: no outbound calls from the server, local SQLite only.
os.environ.setdefault("ENABLE_LIVE_FETCH", "false")
os.environ.setdefault("GRAPH_PRESET", "dev")              # tests use the small dev graph for speed
os.environ.setdefault("USE_LOCAL_DEV_DB", "true")
os.environ.setdefault("LOCAL_DB_PATH", str(ROOT / "data" / "cache" / "test_bengaluru_aqi.sqlite3"))
