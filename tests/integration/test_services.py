"""Opt in to read-only local database and trusted existing artifact checks."""

import os

import pytest
from sqlalchemy import text

pytestmark = pytest.mark.integration


def test_local_database():
    if os.getenv("RESEARCHIQ_TEST_DATABASE") != "1":
        pytest.skip("Set RESEARCHIQ_TEST_DATABASE=1 for read-only local DB checks")
    from src.api.main import db_engine

    with db_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM inflation_data")).scalar_one()
        assert count >= 0
        assert (
            conn.execute(
                text("""
            SELECT count(*) FROM (
              SELECT country_code, year FROM inflation_data
              GROUP BY country_code, year HAVING count(*) > 1
            ) duplicates
        """)
            ).scalar_one()
            == 0
        )


def test_existing_artifact():
    from src.api.main import load_model
    from src.config import MODEL_PATH

    if not MODEL_PATH.exists():
        pytest.skip("No existing model; run the documented training command")
    assert load_model(MODEL_PATH) is not None


def test_real_api():
    if os.getenv("RESEARCHIQ_TEST_DATABASE") != "1":
        pytest.skip("Set RESEARCHIQ_TEST_DATABASE=1 for read-only local API checks")
    from fastapi.testclient import TestClient

    from src.api.main import app
    from src.config import MODEL_PATH, SUPPORTED_COUNTRIES

    if not MODEL_PATH.exists():
        pytest.skip("No existing model")
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "healthy"
        for country in SUPPORTED_COUNTRIES:
            response = client.get(f"/inflation/{country}")
            assert response.status_code == 200
            records = response.json()["records"]
            assert records
            assert [r["year"] for r in records] == sorted(r["year"] for r in records)
        response = client.post(
            "/predict", json={"country_code": "IND", "lag_1": 5.7, "lag_2": 6.7, "lag_3": 5.1}
        )
        assert response.status_code == 200
        assert response.json()["predicted_inflation"] == pytest.approx(6.096)
