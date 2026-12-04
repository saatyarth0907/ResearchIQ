from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from src.api import main


@pytest.fixture
def client(monkeypatch):
    model = MagicMock()
    model.predict.return_value = np.array([6.1])
    monkeypatch.setattr(main, "load_model", lambda _: model)
    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.mappings.return_value.all.return_value = [
        {"year": 2024, "inflation": 5.0}
    ]
    monkeypatch.setattr(main, "db_engine", engine)
    with TestClient(main.app) as client:
        yield client


PAYLOAD = dict(country_code="IND", lag_1=5.7, lag_2=6.7, lag_3=5.1)


def test_health(client):
    assert client.get("/health").json() == {
        "status": "healthy",
        "model_loaded": True,
        "database_available": True,
    }


def test_predict(client):
    response = client.post("/predict", json={**PAYLOAD, "country_code": "ind"})
    assert response.status_code == 200
    assert response.json()["predicted_inflation"] == 6.1
    features = main.model_state["model"].predict.call_args.args[0]
    assert features.iloc[0].rolling_mean_3 == pytest.approx(17.5 / 3)


@pytest.mark.parametrize(
    "change",
    [
        {"country_code": "INVALID"},
        {"country_code": "XXX"},
        {"lag_1": 100001},
        {"lag_2": None},
        {"lag_3": "Infinity"},
        {"extra": 1},
    ],
)
def test_invalid_inputs(client, change):
    assert client.post("/predict", json={**PAYLOAD, **change}).status_code == 422


def test_unavailable_model(client):
    main.model_state.clear()
    assert client.post("/predict", json=PAYLOAD).status_code == 503


@pytest.mark.parametrize("output", [np.nan, np.inf])
def test_nonfinite_output(client, output):
    main.model_state["model"].predict.return_value = [output]
    assert client.post("/predict", json=PAYLOAD).status_code == 500


def test_inference_failure(client):
    main.model_state["model"].predict.side_effect = ValueError("broken")
    assert client.post("/predict", json=PAYLOAD).status_code == 500


def test_inflation(client):
    assert client.get("/inflation/ind").json()["records"] == [{"year": 2024, "inflation": 5.0}]
    assert client.get("/inflation/XXX").status_code == 422
    args = main.db_engine.connect.return_value.__enter__.return_value.execute.call_args
    assert args.args[1] == {"country": "IND"}


def test_database_unavailable(client):
    main.db_engine.connect.side_effect = OperationalError("connection", {}, Exception("offline"))
    assert client.get("/inflation/IND").status_code == 503
    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert not health["database_available"]


def test_start_without_artifact(monkeypatch):
    def fail(_):
        raise FileNotFoundError("missing")

    monkeypatch.setattr(main, "load_model", fail)
    monkeypatch.setattr(main, "db_engine", MagicMock())
    with TestClient(main.app) as client:
        assert not client.get("/health").json()["model_loaded"]
        assert client.post("/predict", json=PAYLOAD).status_code == 503
    assert not main.model_state


def test_routes():
    paths = main.app.openapi()["paths"]
    assert {"/health", "/inflation/{country_code}", "/predict"} <= paths.keys()
