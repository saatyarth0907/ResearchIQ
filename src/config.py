"""Shared configuration; .env values never override the process environment."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://localhost/researchiq")
MODEL_PATH = Path(
    os.getenv("RESEARCHIQ_MODEL_PATH", PROJECT_ROOT / "models/inflation_ridge.joblib")
)
CSV_PATH = PROJECT_ROOT / "data/raw/inflation.csv"
SUPPORTED_COUNTRIES = frozenset({"IND", "USA", "DEU", "JPN", "BRA"})
