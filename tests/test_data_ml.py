from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.analysis.inflation_analysis import summarize_inflation
from src.ingestion import load_database, world_bank
from src.models.features import FEATURES, prediction_features, training_features, validate_data
from src.models.train import train


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "country": ["India"] * 10,
            "country_code": ["IND"] * 10,
            "year": range(2010, 2020),
            "inflation": np.arange(10, dtype=float),
        }
    )


def test_calendar_features(frame):
    data = training_features(frame)
    assert data.iloc[0].year == 2013
    assert data.iloc[0].lag_1 == 2
    assert data.iloc[0].rolling_mean_3 == 1
    gapped = training_features(frame[frame.year != 2013])
    assert not gapped.year.isin([2014, 2015, 2016]).any()
    changed = frame.copy()
    changed.loc[changed.year == 2019, "inflation"] = 1000
    pd.testing.assert_frame_equal(data[FEATURES], training_features(changed)[FEATURES])


@pytest.mark.parametrize(
    "column,value",
    [("inflation", np.inf), ("year", 2010.5), ("country_code", "XXX"), ("country", "")],
)
def test_validate(frame, column, value):
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_data(frame)


def test_duplicate(frame):
    with pytest.raises(ValueError):
        validate_data(pd.concat([frame, frame]))


def test_training(frame):
    model, metrics = train(frame, cutoff=2016)
    result = model.predict(prediction_features("IND", 9, 8, 7))
    assert np.isfinite(result).all()
    assert metrics["training_rows"] == 4
    assert metrics["test_rows"] == 3
    assert metrics["ridge_mae"] >= 0
    with pytest.raises(ValueError):
        train(frame, cutoff=2100)


def test_stats(frame):
    assert summarize_inflation(frame, 2010, 2019).loc["India", "mean"] == 4.5
    with pytest.raises(ValueError):
        summarize_inflation(frame, 2020, 2000)


def record(value=5):
    return {"country": {"value": "India"}, "countryiso3code": "IND", "date": "2024", "value": value}


def test_transform():
    result = world_bank.transform_data([record(), record(), record(None)])
    assert len(result) == 1
    assert result.iloc[0].year == 2024
    assert world_bank.transform_data([]).empty


def test_pagination(monkeypatch):
    response = MagicMock()
    response.json.side_effect = [[{"pages": 2}, [record()]], [{"pages": 2}, [record(6)]]]
    request = MagicMock(return_value=response)
    monkeypatch.setattr(world_bank.requests, "get", request)
    assert len(world_bank.fetch_inflation_data()) == 2
    assert request.call_args.kwargs["params"]["page"] == "2"
    response.json.side_effect = None
    response.json.return_value = {"error": "bad"}
    with pytest.raises(ValueError):
        world_bank.fetch_inflation_data()


def test_loader_transaction(frame, monkeypatch, tmp_path):
    path = tmp_path / "input.csv"
    frame.to_csv(path, index=False)
    engine = MagicMock()
    monkeypatch.setattr(load_database, "CSV_PATH", path)
    monkeypatch.setattr(load_database, "create_engine", lambda _: engine)
    load_database.load_inflation_data()
    conn = engine.begin.return_value.__enter__.return_value
    assert conn.execute.call_count == 11
    assert "ON CONFLICT" in str(conn.execute.call_args.args[0])
    engine.dispose.assert_called_once()
    conn.execute.side_effect = RuntimeError("failure")
    with pytest.raises(RuntimeError):
        load_database.load_inflation_data()
    assert engine.dispose.call_count == 2
    assert engine.begin.return_value.__exit__.call_args.args[0] is RuntimeError
