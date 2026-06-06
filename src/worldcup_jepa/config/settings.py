from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class Settings:
    api_football_base_url: str
    api_football_key: str | None
    project_root: Path
    database_path: Path
    raw_data_dir: Path
    states_dir: Path
    training_samples_dir: Path
    request_timeout_seconds: int

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        root = project_root or PROJECT_ROOT
        load_dotenv(root / ".env")
        database_path = root / os.getenv(
            "WORLDCUP_JEPA_DATABASE_PATH",
            "data/normalized/worldcup_jepa.sqlite3",
        )
        raw_data_dir = root / os.getenv("WORLDCUP_JEPA_RAW_DATA_DIR", "data/raw")
        states_dir = root / os.getenv("WORLDCUP_JEPA_STATES_DIR", "data/states")
        training_samples_dir = root / os.getenv(
            "WORLDCUP_JEPA_TRAINING_SAMPLES_DIR",
            "data/training_samples",
        )
        return cls(
            api_football_base_url=os.getenv(
                "API_FOOTBALL_BASE_URL",
                "https://v3.football.api-sports.io",
            ),
            api_football_key=os.getenv("API_FOOTBALL_KEY"),
            project_root=root,
            database_path=database_path,
            raw_data_dir=raw_data_dir,
            states_dir=states_dir,
            training_samples_dir=training_samples_dir,
            request_timeout_seconds=int(
                os.getenv("WORLDCUP_JEPA_REQUEST_TIMEOUT_SECONDS", "30")
            ),
        )

    def ensure_directories(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.states_dir.mkdir(parents=True, exist_ok=True)
        self.training_samples_dir.mkdir(parents=True, exist_ok=True)
