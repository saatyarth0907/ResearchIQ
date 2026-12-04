"""Calendar-aware training features shared with inference."""

import numpy as np
import pandas as pd

from src.config import SUPPORTED_COUNTRIES

FEATURES = ["country_code", "lag_1", "lag_2", "lag_3", "rolling_mean_3"]


def validate_data(df):
    required = ["country", "country_code", "year", "inflation"]
    if not set(required).issubset(df.columns):
        raise ValueError("Missing required CSV columns")
    data = df[required].copy()
    if data.isna().any().any():
        raise ValueError("Missing data")
    if not data["country_code"].isin(SUPPORTED_COUNTRIES).all():
        raise ValueError("Unsupported country code")
    if not data["country"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Invalid country name")
    for column in ["year", "inflation"]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all():
            raise ValueError("Non-finite data")
    if not (data["year"].between(1900, 2100) & data["year"].eq(data["year"].round())).all():
        raise ValueError("Invalid calendar year")
    if data.duplicated(["country_code", "year"]).any():
        raise ValueError("Duplicate country-year records")
    if data.groupby("country_code")["country"].nunique().gt(1).any():
        raise ValueError("Conflicting country names")
    data["year"] = data["year"].astype(int)
    return data.sort_values(["country_code", "year"]).reset_index(drop=True)


def prediction_features(country, lag_1, lag_2, lag_3):
    values = np.array([lag_1, lag_2, lag_3], dtype=float)
    if country not in SUPPORTED_COUNTRIES or not np.isfinite(values).all():
        raise ValueError("Invalid prediction inputs")
    return pd.DataFrame([[country, *values, values.mean()]], columns=FEATURES)


def training_features(df):
    data = validate_data(df)
    # Join by calendar year so gaps cannot masquerade as consecutive observations.
    for lag in (1, 2, 3):
        prior = data[["country_code", "year", "inflation"]].copy()
        prior["year"] += lag
        data = data.merge(
            prior.rename(columns={"inflation": f"lag_{lag}"}),
            on=["country_code", "year"],
            how="left",
            validate="one_to_one",
        )
    data["rolling_mean_3"] = data[["lag_1", "lag_2", "lag_3"]].mean(axis=1)
    return data.dropna(subset=FEATURES).reset_index(drop=True)
