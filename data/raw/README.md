# Inflation snapshot

`inflation.csv` is the existing public World Bank indicator FP.CPI.TOTL.ZG
(consumer price inflation, annual %) snapshot for BRA, DEU, IND, JPN and USA.
The audit found 308 unique country/year rows, covering 1960–2025 overall;
coverage differs by country. The original fetch timestamp was not recorded.
This snapshot is small and is intentionally included for offline reproducibility.
Refresh explicitly using `python -m src.ingestion.world_bank`; that replaces
the CSV, but does not change the database until the loader is invoked.
Source endpoint: https://api.worldbank.org/v2/country/IN;US;DE;JP;BR/indicator/FP.CPI.TOTL.ZG
Check World Bank data terms before redistributing an updated snapshot.
