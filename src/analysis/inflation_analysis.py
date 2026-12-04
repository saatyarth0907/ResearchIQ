import matplotlib.pyplot as plt
import pandas as pd

from src.config import CSV_PATH
from src.models.features import validate_data


def summarize_inflation(data, start=2000, end=2024):
    if start > end:
        raise ValueError("Start year must precede end year")
    frame = validate_data(data)
    frame = frame[frame.year.between(start, end)]
    return frame.groupby("country")["inflation"].agg(
        ["count", "mean", "median", "std", "min", "max"]
    )


def main():
    df = validate_data(pd.read_csv(CSV_PATH))
    df = df[df.year.between(2000, 2024)]
    print(summarize_inflation(df).round(2))
    for country, group in df.groupby("country"):
        plt.plot(group.year, group.inflation, label=country)
    plt.title("Annual Inflation by Country (2000–2024)")
    plt.xlabel("Year")
    plt.ylabel("Inflation (%)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
