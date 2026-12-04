from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "dashboard/app.py"


@pytest.fixture
def ui(monkeypatch):
    def request(method, url, **kwargs):
        response = MagicMock()
        if url.endswith("/health"):
            response.json.return_value = {
                "status": "healthy",
                "model_loaded": True,
                "database_available": True,
            }
        elif url.endswith("/predict"):
            response.json.return_value = {"predicted_inflation": 5.4}
        else:
            response.json.return_value = {
                "records": [
                    {"year": 2022, "inflation": 6.0},
                    {"year": 2023, "inflation": 5.0},
                    {"year": 2024, "inflation": 4.0},
                ]
            }
        return response

    monkeypatch.setattr(requests, "request", request)
    return AppTest.from_file(str(APP), default_timeout=20).run()


@pytest.mark.parametrize(
    "page",
    ["Overview", "Country Comparison", "AI Forecasting", "Research Reports", "System Health"],
)
def test_pages(ui, page):
    ui.sidebar.radio[0].set_value(page).run()
    assert not ui.exception
    if page == "AI Forecasting":
        ui.button[0].click().run()
        assert not ui.exception
        assert any("5.40" in metric.value for metric in ui.metric)


def test_backend_offline(ui, monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "request", fail)
    ui.sidebar.radio[0].set_value("System Health").run()
    assert not ui.exception
    assert len(ui.error) == 1
