import pandas as pd
import requests

from src.config import CSV_PATH
from src.models.features import validate_data

COUNTRIES = ["IN", "US", "DE", "JP", "BR"]
INDICATOR = "FP.CPI.TOTL.ZG"

BASE_URL = "https://api.worldbank.org/v2"

OUTPUT_PATH = CSV_PATH


def fetch_inflation_data():
    """Fetch inflation data from the World Bank."""

    countries = ";".join(COUNTRIES)

    url = f"{BASE_URL}/country/{countries}/indicator/{INDICATOR}"

    records = []
    page = 1
    while True:
        response = requests.get(
            url, params={"format": "json", "per_page": "1000", "page": str(page)}, timeout=30
        )
        response.raise_for_status()
        payload = response.json()
        if (
            not isinstance(payload, list)
            or len(payload) != 2
            or not isinstance(payload[0], dict)
            or not isinstance(payload[1], list)
        ):
            raise ValueError("Unexpected World Bank API response")
        records.extend(payload[1])
        pages = int(payload[0].get("pages", 1))
        if pages < 1 or pages > 1000:
            raise ValueError("Invalid World Bank pagination")
        if page >= pages:
            return records
        page += 1


def transform_data(records):
    """Convert API records to a clean DataFrame."""

    rows = []

    for record in records:
        rows.append(
            {
                "country": record["country"]["value"],
                "country_code": record["countryiso3code"],
                "year": int(record["date"]),
                "inflation": record["value"],
            }
        )

    df = pd.DataFrame(
        rows,
        columns=[
            "country",
            "country_code",
            "year",
            "inflation",
        ],
    )

    df = df.dropna(subset=["inflation"])

    df = df.drop_duplicates(subset=["country_code", "year"])

    df = df.sort_values(by=["country_code", "year"])

    return validate_data(df.reset_index(drop=True))


def main():
    print("Fetching World Bank inflation data...")

    records = fetch_inflation_data()

    df = transform_data(records)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {len(df)} records.")
    print(df.head())


if __name__ == "__main__":
    main()
