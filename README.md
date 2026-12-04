# ResearchIQ

An economic research learning project for exploring annual inflation in India,
the United States, Germany, Japan and Brazil. It brings historical data,
cross-country comparisons and an experimental Ridge Regression forecast into
one Streamlit dashboard.

Economic datasets and forecasting scripts often live in disconnected notebooks.
ResearchIQ connects ingestion, a relational database, a validated API and a
readable dashboard. It is an educational prototype, not an official forecast.

## Project snapshot

| Dashboard page | What you can explore |
| --- | --- |
| **Overview** | Latest inflation, historical average, highest recorded rate and annual trends for one country. |
| **Country Comparison** | Inflation charts and descriptive statistics across selected economies. |
| **AI Forecasting** | A one-year Ridge prediction compared with historical observations and a last-value baseline. |
| **Research Reports** | Imported research JSON, findings, evidence IDs and limitations; automatic generation is not implemented. |
| **System Health** | Backend availability, database connectivity and model-loading status. |

**Coverage:** India, United States, Germany, Japan and Brazil. The included
snapshot contains 308 annual observations spanning 1960–2025 overall, with
different coverage by country.

**Data flow:** World Bank → CSV → PostgreSQL → FastAPI → Streamlit.
Training reads the CSV and produces a local model consumed by FastAPI.

**Current stage:** Local educational prototype. Forecast accuracy is not
established for the saved model; retrieval, Ollama and automated research
remain future work. See [Screenshots](#screenshots) for visual preview status.

## Implemented features

- Paginated World Bank ingestion, validated CSV transformations and transactional
  PostgreSQL upserts keyed by country/year.
- Overview, Country Comparison, AI Forecasting, Research Reports and System Health.
- A single FastAPI application with `GET /health`, `GET /inflation/{country_code}`
  and `POST /predict`. Missing database/model services degrade gracefully.
- Calendar-aware training with chronological holdout, preprocessing fitted only
  on training data, Ridge predictions and a persistence comparison.
- PDF text extraction, page-aware chunking and an optional 384-dimensional
  embedding demonstration. Vector SQL is provided as a schema only.
- Imported report JSON structure validation. This does **not** establish factual
  correctness, citation validity or retrieval quality.

## Actual architecture

```mermaid
flowchart TD
    WB[World Bank API] --> ING[src.ingestion.world_bank]
    ING --> CSV[data/raw/inflation.csv]
    CSV --> LOAD[src.ingestion.load_database]
    LOAD --> DB[(PostgreSQL inflation tables)]
    CSV --> TRAIN[src.models.train]
    TRAIN --> MODEL[Trusted local joblib artifact]
    CSV --> STATS[src.analysis.inflation_analysis]
    DB --> API[src.api.main - single FastAPI app]
    MODEL --> API
    API --> UI[Streamlit - five dashboard pages]
    JSON[Imported report JSON] --> VALIDATE[src.reports - structure only]
    VALIDATE --> UI
    PDF[Local PDF] --> EXTRACT[src.rag.pdf_processor]
    EXTRACT --> EMBED[src.rag.embeddings - demo only]
    SCHEMA[sql/rag_schema.sql] -. optional DDL only .-> VECTOR[(pgvector tables)]
```

There is no connection from the embedding demo to vector storage or from vector
storage to the API. Ollama, semantic retrieval, source-grounded generation,
research automation and LLM evaluation are not implemented. SciPy is used
transitively by scikit-learn; there is no Statsmodels analysis module.

## Stack and prerequisites

Python **3.12**, PostgreSQL 16 recommended, SQLAlchemy/Psycopg, pandas/NumPy,
scikit-learn **1.6.1**, FastAPI/Pydantic, Streamlit/Plotly, joblib and optional
PyMuPDF/Sentence Transformers/pgvector. Docker Compose is optional.

The repository root is the directory containing this README and pyproject.toml.
In the supplied workspace this is the inner `researchiq/` directory. Both the
outer workspace and this directory have Git metadata; choose this inner repo
for publication. Do not add it to the outer repo as an embedded repository.

## Install locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -e '.[dev]'
cp .env.example .env
```

`requirements.lock` records the exact core, development and PDF dependencies
used in the audit on macOS ARM64/Python 3.12. Other platforms have not been
verified. For the optional embedding demo install `python -m pip install -e '.[rag]'`;
its transformer/model downloads are not covered by that lock.
`.env` is loaded from the project root without overriding process variables.
Set a real database password locally; do not commit `.env`.

## PostgreSQL setup and ingestion

Create a dedicated role and database using an administrative PostgreSQL account:

```bash
createuser --pwprompt researchiq
createdb -O researchiq researchiq
# psql uses a native PostgreSQL URL, not SQLAlchemy's +psycopg URL.
psql -h localhost -U researchiq -d researchiq -f sql/schema.sql
```

Set `DATABASE_URL=postgresql+psycopg://researchiq:YOUR_PASSWORD@localhost:5432/researchiq`
in `.env` (percent-encode URL-special password characters).

```bash
# Optional: refresh the included public CSV using the World Bank API.
python -m src.ingestion.world_bank
# Writes/upserts the configured database: run only on your intended database.
python -m src.ingestion.load_database
```

Loading is atomic and repeatable; existing country/year values are updated from
the input CSV. Nothing is loaded automatically on application startup. Missing
inflation observations are omitted, never interpolated. The schema includes
keys, year bounds and a finite-value constraint for fresh databases.
`CREATE TABLE IF NOT EXISTS` is **not** a migration system: existing databases
need separately reviewed migrations to adopt new constraints. Back up data
before schema changes. The audit did not migrate or write to the local database.

## Models and training

```bash
python -m src.models.train
# Keep a current artifact while generating an alternative:
python -m src.models.train --output models/candidate.joblib --cutoff 2018
```

The default command refuses to overwrite an existing model. It writes a joblib
pipeline and a sibling `.metrics.json` file. Country, the previous three
**consecutive calendar years**, and their mean are the inference features.
Training uses a common year cutoff across countries. MAE and baseline MAE are
computed from actual holdout predictions; no confidence intervals are produced.
See [models/README.md](models/README.md) for the preserved model's provenance limits.
A candidate trained during the audit with the included snapshot and a 2018 cutoff
had MAE **21.834 percentage points**, versus **1.601** for persistence (34 holdout
rows). This poor result does not validate the preserved model, whose training
metrics are unknown; the candidate was saved outside the repository and did not
replace it. Better modeling and validation are required before accuracy claims.
Only load trusted joblib artifacts. A missing/incompatible artifact leaves
`/predict` unavailable with HTTP 503 while other routes remain accessible.

## Run backend and dashboard

From the repository root, in separate activated terminals:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 and API docs at http://127.0.0.1:8000/docs.
`/health` is a liveness endpoint returning HTTP 200 plus component status; inspect
`status`, `database_available` and `model_loaded` for readiness. Unsupported
countries/invalid inputs return 422; unavailable dependencies return 503.
An empty country dataset returns an empty `records` list. Example:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"country_code":"IND","lag_1":5.7,"lag_2":6.7,"lag_3":5.1}'
```

Set `RESEARCHIQ_API_URL` to change the dashboard backend. The dashboard
uses a light navy/blue theme; styling is scoped to avoid overriding widget text.
Historical values, Ridge predictions and the last-value baseline are labeled
separately. Cached history expires after five minutes.

## RAG, reports and LLM configuration

```bash
python -m pip install -e '.[rag]'
# Supply a non-sensitive, text-based PDF at data/documents/sample_report.pdf.
python -m src.rag.pdf_processor
python -m src.rag.embeddings
# Optional pgvector installation must be available on the PostgreSQL server:
psql -h localhost -U researchiq -d researchiq -f sql/rag_schema.sql
```

The embedding demo downloads `sentence-transformers/all-MiniLM-L6-v2` on first
use. It checks finite `(number_of_chunks, 384)` vectors but does not persist or
retrieve them. Scanned PDFs require external OCR; blank documents fail clearly.
Documents and generated reports are ignored by Git.

No Ollama model or URL setting is consumed by this codebase. Local LLM calls,
timeouts, numerical claim checking and genuine RAG evaluation remain roadmap
work. The Research Reports page accepts `reports/generated/research_*.json`
(or `RESEARCHIQ_REPORT_DIR`) with this shape:

```json
{"report":{"title":"Example","executive_summary":"Summary","findings":[
  {"statement":"Claim requiring review","evidence_ids":["source-1"]}],
  "limitations":["Human review required"]},"evaluation":{}}
```

Report parsing checks structure only; evidence IDs are displayed without
resolving or validating their sources. Imported evaluation metadata is untrusted.

## Tests and checks

```bash
ruff check .
ruff format --check .
python -m compileall -q src dashboard tests
mypy src
pytest -m 'not integration'
# Optional read-only DB/artifact checks, using DATABASE_URL from .env:
RESEARCHIQ_TEST_DATABASE=1 pytest tests/integration
```

Unit tests mock HTTP, model and database dependencies; no paid API or LLM is
required. Streamlit AppTest exercises all five pages. PDF tests use a generated
fixture. Integration checks are separately marked and do not mutate data.
The original model is excluded from clean clones, so its integration check skips
until an artifact is generated. CI runs unit/UI checks on Python 3.12.

## Docker

```bash
cp .env.example .env  # If not already present; set POSTGRES_PASSWORD.
python -m src.models.train  # Or retain an existing trusted compatible model.
docker compose config --quiet
docker compose build
docker compose up -d
# Explicitly import data into the Compose database:
docker compose exec backend python -m src.ingestion.load_database
docker compose logs -f backend frontend
```

Compose provides pgvector-enabled PostgreSQL, persistent storage, backend and
frontend. It uses service DNS (`db`, `backend`), not a host PostgreSQL socket.
Ports bind only to loopback. The existing models directory is mounted read-only;
images do not bake in private documents, credentials or serialized models.
Database schema initialization runs only for a new volume. Backend health checks
measure liveness, so missing data/model does not block the UI error states.
Use an alphanumeric Compose development password, or URL-encode it in an explicit
DATABASE_URL override. `docker compose down` retains data; do not remove volumes
unless you intend to delete that database. Docker builds were not executable in
the audit environment because Docker was not installed.

## Screenshots

No screenshots are included yet. Browser access was unavailable during the
audit. Capture Overview, Comparison and Forecasting after a manual desktop and
mobile readability review; automated page tests do not prove visual contrast.

## Limitations and roadmap

1. Finish manual browser QA and Docker builds on a supported machine.
2. Record model training provenance, data fetch timestamps and dependency hashes;
   evaluate rolling temporal folds and country-specific errors before accuracy claims.
3. Add reviewed DB migrations and isolated PostgreSQL write integration tests.
4. Implement document indexing/retrieval and source metadata before LLM generation.
5. Add Ollama timeouts, structured generation and factual/numerical RAG evaluation.
6. Before any public hosting add authentication, rate limits, HTTPS, backups and
   monitoring. The current services are intended for local development.

See [AUDIT_REPORT.md](AUDIT_REPORT.md) for executed validation and file changes.

---

<div align="center">

**◈ ResearchIQ · A project by [Satyarth](https://github.com/saatyarth0907)**

*Curiosity asks the question. Data tells the story.*

</div>
