import pandas as pd
from sqlalchemy import create_engine, text

from src.config import CSV_PATH, DATABASE_URL
from src.models.features import validate_data


def load_inflation_data():
    print("Starting database loading...")

    df = pd.read_csv(CSV_PATH)

    print(f"Found {len(df)} records in CSV")

    df = validate_data(df)

    engine = create_engine(DATABASE_URL)

    try:
        with engine.begin() as conn:
            countries = df[["country_code", "country"]].drop_duplicates("country_code")

            for row in countries.to_dict("records"):
                conn.execute(
                    text("""
                        INSERT INTO countries
                            (country_code, country_name)
                        VALUES (:code, :name)
                        ON CONFLICT (country_code)
                        DO UPDATE SET
                            country_name = EXCLUDED.country_name
                    """),
                    {
                        "code": row["country_code"],
                        "name": row["country"],
                    },
                )

            for row in df.to_dict("records"):
                conn.execute(
                    text("""
                        INSERT INTO inflation_data
                            (country_code, year, inflation)
                        VALUES (:code, :year, :inflation)
                        ON CONFLICT (country_code, year)
                        DO UPDATE SET
                            inflation = EXCLUDED.inflation
                    """),
                    {
                        "code": row["country_code"],
                        "year": int(row["year"]),
                        "inflation": float(row["inflation"]),
                    },
                )

    finally:
        engine.dispose()
    print(f"Successfully processed {len(df)} records!")


if __name__ == "__main__":
    load_inflation_data()
