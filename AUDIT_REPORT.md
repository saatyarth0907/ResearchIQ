# ResearchIQ stabilization audit

Audit date: 4 December 2026. Target: Python 3.12. Validation used a separate
temporary environment; existing Python 3.9 and RAG environments were preserved.

## A. Project audit summary

The original repository contained working ingestion and database-loading scripts,
a three-route FastAPI application, five Streamlit views, a fitted Ridge model,
an analysis script, PDF extraction and an embedding demonstration. It did not
contain dependency metadata, Docker definitions or meaningful documentation.
The notebook and Markdown analysis report were zero-byte placeholders. Package
`__init__.py` files are intentional package markers, not feature implementations.
See the README architecture diagram for actual module relationships.

Important findings and implemented corrections:

- API model path pointed at `src/models` rather than the root artifact directory.
  Shared root-resolved configuration fixes this and other working-directory paths.
- Python 3.12's existing environment had no pandas/dashboard dependencies, and
  scikit-learn 1.9.1 could not deserialize the 1.6.1 artifact. Dependency metadata
  targets Python 3.12, pins scikit-learn 1.6.1 and records a tested dependency lock.
- Missing or incompatible models previously aborted API startup. Startup now
  logs the failure and keeps history/health accessible; prediction returns 503.
  Model loading validates the expected feature names and a finite probe.
- Health formerly reported healthy regardless of DB status. It now checks the
  inflation table and reports degraded component state. HTTP 200 means liveness.
- API schemas validate countries, numeric bounds, finite values and extra request
  fields; response schemas validate stored data and prediction outputs.
  SQL stays parameterized. Inference/DB errors use suitable status codes and logs.
- Database loader configuration was hardcoded and engine disposal was skipped on
  errors. Configuration is shared; validated data is upserted in one transaction
  with disposal in `finally`. Duplicate keys, nonfinite values, fractional years,
  missing fields and conflicting country names are rejected before writes.
- Ingestion now follows World Bank pagination and resolves its CSV path from the
  project root. Null inflation observations are dropped rather than fabricated.
- Analysis no longer performs file I/O or opens plots merely on import. A reusable
  statistics function and explicit CLI preserve its descriptive analysis.
- A reproducible training command shares inference feature construction, joins
  lag observations by calendar year, chronologically splits all countries, and
  fits preprocessing on training rows only. It refuses overwrites by default.
- Dashboard styling no longer imports external fonts or uses broad `html/body`,
  wildcard generated-class, all-text, or all-select-span overrides. Sidebar brand,
  navigation, metrics and hero styles are scoped; native widgets use the light
  Streamlit theme. Charts use linear interpolation for annual observations.
  API/malformed data errors, missing comparisons and degraded health are handled.
- Forecasts distinguish history, ML prediction and persistence, state the lack
  of validated intervals, and disclose missing validation metrics for the saved model.
- PDF handling retains short final chunks, validates chunk settings, reports
  missing/textless/encrypted documents and preserves page metadata. Embedding
  checks enforce finite 384-dimensional vectors. Heavy model import is lazy.
- Report imports validate JSON structure with Pydantic. Removed the instruction
  to run an absent “Phase 7” workflow; imported evaluation metadata is labeled
  unverified. This is not factual/citation or RAG-quality evaluation.
- Optional vector DDL now explicitly enables the extension and checks page numbers.
  Fresh economic schema rejects nonfinite values. No local schema was altered.

### Preserved artifacts and ML evidence

The two original model files were identical and remain untouched. SHA256:
`9e95c02665100d36809f6b90811a83051c5e72cdaa17a7a3d58463d6f303fff0`.
Both load with scikit-learn 1.6.1. The fitted pipeline is StandardScaler,
OneHotEncoder(handle_unknown='ignore') and Ridge(alpha=1). The saved artifact's
original training chronology, data provenance and metrics cannot be recovered
from the empty notebook, so leakage and accuracy of that original training
cannot be certified.

A **separate candidate** was trained into a temporary directory, never over the
existing artifact. With a 2018 cutoff: 259 training rows, 34 holdout rows,
Ridge MAE **21.83431867 pp**, persistence MAE **1.60051419 pp**. This is poor
performance and motivates country/era diagnostics and better temporal evaluation.
The candidate loaded successfully and predicted 6.42817228 for the probe inputs.
These metrics apply only to that new candidate, not the dashboard's saved model.

### Incomplete/unused components

No semantic-search, vector indexing/storage pipeline, Ollama inference,
source-grounded generation, research automation, numerical claim evaluation or
LLM-quality evaluation code exists. No Statsmodels module exists. The local DB
has pgvector 0.8.7 and both research tables, but that does not establish a working
RAG pipeline. Actual Sentence Transformer download/encoding was not executed.
Empty notebook/report placeholders and duplicate notebook model are retained
locally and excluded from publication. The 3.6 MB sample PDF is excluded too.

## B. File changes

Every project file was initially untracked in the inner Git repository, so Git
cannot show a conventional before/after diff. These are the meaningful changes
relative to the inspected starting files:

| Files modified | Purpose |
| --- | --- |
| `src/api/main.py` | Correct configuration/model loading, lifecycle cleanup, schemas, structured event logs, health and errors |
| `dashboard/app.py` | Scoped design, readable forecast distinctions, defensive responses, validated reports and honest missing-feature states |
| `src/ingestion/world_bank.py` | Pagination, root paths and shared validation |
| `src/ingestion/load_database.py` | Shared config/validation and safe engine cleanup |
| `src/analysis/inflation_analysis.py` | Reusable statistics and import-safe CLI |
| `src/rag/pdf_processor.py` | Textless/missing/encrypted PDF handling and short chunk retention |
| `src/rag/embeddings.py` | Root paths, lazy transformer loading and vector contract |
| `sql/schema.sql`, `sql/rag_schema.sql` | Fresh-schema finite/page checks and explicit vector extension |
| `tests/test_api.py` | Isolated endpoint, validation and failure-case coverage |
| `README.md` | Actual architecture, setup, execution, training, Docker and limitations |

| Files created | Purpose |
| --- | --- |
| `src/config.py` | Shared `.env` and root-resolved paths |
| `src/models/features.py`, `src/models/train.py` | Validated calendar-aware features and reproducible, non-overwriting training |
| `src/reports.py`, `src/rag/__init__.py` | Report schemas and explicit RAG package |
| `tests/test_data_ml.py` | Ingestion, transformation, transactions, statistics and ML tests |
| `tests/test_rag_reports.py` | Generated PDF, chunking, vector and report-structure tests |
| `tests/test_dashboard.py` | All five pages, forecast action and offline backend |
| `tests/integration/test_services.py` | Opt-in read-only PostgreSQL and real API/artifact checks |
| `pyproject.toml`, `requirements.lock`, `.python-version` | Python 3.12 installation and tested versions |
| `.env.example`, `.gitignore`, `.dockerignore` | Portable config and exclusion of secrets/private/generated content |
| `Dockerfile`, `compose.yaml` | Backend/frontend stages, private DB networking, persistence and health checks |
| `.github/workflows/ci.yml` | Syntax, lint, format, type and unit/UI checks |
| `models/README.md`, `data/raw/README.md` | Artifact/data provenance and regeneration notes |
| `AUDIT_REPORT.md` | This evidence and release checklist |

The outer workspace also received a `.gitignore` to protect its virtual
environment. The existing `.streamlit/config.toml` already had an appropriate
light theme and was retained. No database rows or original datasets/models were
changed, and no local files were deleted.

## C. Executed validation

| Check | Result |
| --- | --- |
| Full pytest with explicitly enabled read-only integrations | **40 passed, 0 failed, 0 skipped** |
| Ruff lint | Passed |
| Ruff format | Passed, 26 Python files formatted |
| Python compileall, source/dashboard/tests | Passed |
| mypy on `src` | Passed, 16 source files |
| Editable install from pyproject | Passed in isolated Python 3.12.16 environment |
| pip check | No broken requirements |
| API OpenAPI route definitions | All three required routes present |
| Real backend startup on loopback | Passed |
| Real `GET /health` | HTTP 200, healthy, model loaded and DB available |
| Real history requests | HTTP 200 for all five supported countries |
| Real `POST /predict` | HTTP 200, 6.096 for IND and lags 5.7, 6.7, 5.1 |
| Streamlit startup and HTTP health | Passed |
| All five pages and forecast button | Passed using Streamlit AppTest with mocked backend |
| Database read-only integration | Passed; 308 records, keys/constraints inspected, no duplicate keys or nonfinite inflation |
| New training CLI and candidate artifact load | Passed; poor measured quality disclosed above |
| Compose file | YAML parsed; three-service names, networking and URL wiring checked |
| Docker config command and image builds | **Not run: Docker not installed** |
| Manual browser/mobile appearance | **Not verified: browser access host unavailable** |
| Live World Bank API refresh | Not run; pagination/transformation mocked, existing data preserved |
| Fresh DB schema/init, write/upsert integration | Not run against PostgreSQL; writes tested with transaction mocks only |
| Actual embedding model execution, retrieval and LLM | Not verified/not implemented as distinguished above |

The local PostgreSQL constraints include primary keys, country FK, unique
country/year, year bounds and NOT NULL. The newly added finite-value constraint
is only in fresh-setup SQL, not installed into the existing DB. Country coverage:
BRA 45 years (1981–2025), DEU/IND/JPN 66 each (1960–2025), USA 65 (1960–2024).

Six upstream deprecation warnings remain in the full run: Starlette's httpx
TestClient adapter and PyMuPDF SWIG types. They do not fail the tests. Python 3.9
and cross-platform/Linux dependency behavior are not release-validated. The lock
has exact versions but no cryptographic hashes. Dependency CVE auditing was not
performed, so passing pip check is not a vulnerability certification.

## D. GitHub readiness

Ready for a **reviewable initial commit as a local educational prototype** with
explicit limitations; not a fully production-validated release. Complete browser
QA and Docker builds before claiming those work. Select a license before inviting
reuse: no license choice was assumed on the owner's behalf.

The inner repository is on `main`, has no commits and no remote. The outer
workspace also has separate Git metadata; publish from the inner directory.
No files are staged. No push, history rewrite, branch deletion or deployment was
performed. Pattern scans found no hardcoded personal filesystem paths or common
API-key/private-key signatures in candidate text files; this is a bounded scan,
not proof that no secret could exist. No environment, PDF, cache, binary model,
empty report/notebook or generated report is included in the candidate Git list.
The public 10.6 KB World Bank CSV is intentional. `.env.example` contains example
credentials only; replace those locally. There is no authentication or rate
limiting; loopback-only defaults are appropriate for the current prototype.

After reviewing and approving the files, from the inner repository:

```bash
git status --short --untracked-files=all
git add .
git diff --cached --check
git diff --cached --stat
git diff --cached  # Review text and confirm exclusions before committing.
git commit -m "Stabilize ResearchIQ and document reproducible setup"
# First create an empty GitHub repository, then substitute its actual URL:
git remote add origin https://github.com/YOUR_USERNAME/ResearchIQ.git
git push -u origin main
```

These commands have **not** been executed. `git diff --check` on an unstaged,
untracked repository cannot assess candidate content; Ruff/compilation/text scans
were run independently. The staged review above is necessary after `git add`.

## E. Prioritized next improvements

1. Browser QA at desktop/mobile widths, dropdown states and chart legends; run
   Docker config/build/start checks on a Docker-enabled machine.
2. Diagnose poor Ridge performance across inflation regimes/countries; retain
   persistence as the benchmark, add rolling temporal folds and save provenance.
3. Add versioned migrations and PostgreSQL integration tests in an isolated
   disposable database for real rollback/upsert/constraint verification.
4. Implement document hashing, indexing, source/page metadata and retrieval before
   adding Ollama generation. Evaluate factual grounding separately from JSON form.
5. Add authentication, limits, HTTPS, backup/restore exercises, observability and
   dependency vulnerability scanning before any public hosted deployment.
