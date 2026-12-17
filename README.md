# LEDIS — Large-Scale, Evidence-Grounded Document Intelligence System

**LEDIS is not merely a document summarizer.** It is an evidence-grounded document intelligence system engineered to process multi-document PDF collections while preserving critical facts, exact numerical values, dates, obligations, conditions, and 1-based page-level source provenance across every analytical stage.

> [!IMPORTANT]
> **OpenAI API Key Required for Full AI Functionality**
>
> **A valid OpenAI API key (`OPENAI_API_KEY`) and configured model (`LEDIS_OPENAI_MODEL`) are required to run and test the complete AI-powered LEDIS pipeline** — including contextual LLM fact extraction, OpenAI embeddings and FAISS semantic retrieval, hierarchical summarization, and live natural-language Q&A. See [OpenAI API Configuration](#9-openai-api-configuration) below.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [About LEDIS](#2-about-ledis)
3. [Key Features](#3-key-features)
4. [System Architecture](#4-system-architecture)
5. [Processing Workflow](#5-processing-workflow)
6. [Technology Stack](#6-technology-stack)
7. [Prerequisites](#7-prerequisites)
8. [Installation and Setup](#8-installation-and-setup)
9. [OpenAI API Configuration](#9-openai-api-configuration)
10. [Running the Application](#10-running-the-application)
11. [Using the LEDIS Dashboard](#11-using-the-ledis-dashboard)
12. [Testing and Evaluation](#12-testing-and-evaluation)
13. [Project Structure](#13-project-structure)
14. [Requirements and Technical Considerations](#14-requirements-and-technical-considerations)
15. [Future Enhancements](#15-future-enhancements)

---

## 1. Project Overview

Traditional LLM document pipelines flatten PDFs into lossy summaries, drop exact numeric units and qualifying clauses, mix sources across collections, or present ungrounded model claims as verified truth. LEDIS separates **deterministic extraction and SQLite persistence** from **bounded, verified AI intelligence**:

- Every uploaded PDF is content-addressed by SHA-256 and processed page-by-page without silently discarding failed pages.
- Every extracted claim, summary bullet, contradiction side, numerical aggregate, and Q&A citation retains its `collection_id`, `document_id`, 1-based `page_number`, and supporting evidence text.
- Unverified and stale artifacts are tracked explicitly with SHA-256 page hashes and corpus fingerprints rather than silently promoted as established truth.

---

## 2. About LEDIS

LEDIS is organized around two strictly separated layers coordinated by a single orchestration interface:

- **Deterministic Document Foundation (`core/`, `engines/`, `repository/`)**: Handles PDF upload staging, native text extraction (PyMuPDF), table extraction (pdfplumber), bounded OCR fallback (pytesseract / Tesseract), rule-based fact preservation, page-local chunking, coverage accounting, and read/write SQLite persistence (`ledis.sqlite3` + `SqliteCollectionReader`).
- **Evidence-Grounded Intelligence & UI (`intelligence/`, `ui/`, `app.py`)**: Layers bounded async OpenAI calls with reservation-backed token/cost budgets (`intelligence.sqlite3`), dual FAISS + SQLite FTS5 BM25 retrieval via Reciprocal Rank Fusion (RRF), deterministic verification, hierarchical summarization, contradiction detection, `Decimal`-precision numerical analytics, citation-checked Q&A, an evaluation harness, and an interactive Streamlit dashboard.

---

## 3. Key Features

- **Preservation of Facts, Numbers, Dates, and Conditions**: Extracts and retains raw values, normalized values, units, metrics, entities, reporting periods, obligations, and exceptions alongside verbatim evidence spans.
- **Document & Page-Level Provenance**: Preserves `collection_id`, `document_id`, `page_number` (1-based), `fact_id`, and `chunk_id` end-to-end; supports independent re-hydration via `CollectionReader.get_page()`.
- **Hybrid Keyword & Semantic Retrieval**: Combines persistent collection-isolated FAISS (`IndexFlatIP` cosine similarity) and SQLite FTS5 BM25 indexes via Reciprocal Rank Fusion (`rrf_k`), with deterministic stale-index detection and explicit degraded-mode reporting.
- **Deterministic Evidence Verification**: Validates quotes, normalized numerical values, units, dates, and entity/period/condition co-location against hydrated source pages and SHA-256 page hashes, maintaining `verified`, `unverified`, and `rejected` states.
- **Potential Contradiction Detection**: Identifies conflicting numerical values, conflicting dates/deadlines, opposite-polarity obligations, and cross-document conflicts while guarding against mismatched entities, periods, units, conditions, or calculation bases (`gross` vs. `net`, `actual` vs. `projected`).
- **Conservative Numerical Analytics**: Computes `Decimal`-exact `min`, `max`, `mean`, `median`, period-over-period trends, and MAD-based statistical outliers while refusing unsafe cross-document sums, mixed-unit aggregations, ambiguous period orderings, or missing-entity averages.
- **Hierarchical Summarization**: Produces document-level and collection-level executive summaries via bounded map-reduce batches while maintaining a separate non-truncated Fact Ledger and carrying verification labels through every reduction stage.
- **Evidence-Grounded Q&A with Refusal**: Answers natural-language collection queries using hybrid retrieval, rejects fabricated or ungrounded citations, enforces entity/value co-location checks, requires explicit disclosure of all conflicting values, and returns `insufficient_evidence` when support is lacking.

---

## 4. System Architecture

| Layer / Module Group | Responsibility | Key Components |
| --- | --- | --- |
| **Configuration** | Environment-backed immutable Pydantic v2 contracts | `core/config.py` (`Config`), `intelligence/config.py` (`IntelligenceConfig`) |
| **Foundation Pipeline** | Ingestion, native/OCR extraction, tables, deterministic facts, chunking | `core/pipeline.py` (`process_documents`, `resume_collection`), `engines/*` |
| **Foundation Persistence** | Collection-isolated documents, pages, facts, chunks, coverage, errors | `repository/sqlite.py` (`SqliteRepository`, `SqliteCollectionReader`), `repository/schema.sql` |
| **Intelligence Persistence** | Separate SQLite store for verifications, LLM facts, summaries, contradictions, budgets | `intelligence/store.py` (`IntelligenceStore`, `list_collections`) |
| **AI Client & Embeddings** | Bounded async OpenAI SDK calls, retries, concurrency semaphore, reservation accounting | `intelligence/llm_client.py` (`OpenAIClient`), `intelligence/embeddings.py` (`OpenAIEmbeddingService`) |
| **Retrieval Engine** | Persistent FAISS + SQLite FTS5 BM25 indexing, RRF fusion, page hydration | `intelligence/vector_index.py`, `intelligence/bm25_index.py`, `intelligence/hybrid_retrieval.py` |
| **Intelligence Modules** | Extraction, verification, summarization, contradictions, analytics, Q&A, evaluation | `intelligence/fact_extraction.py`, `verification.py`, `summarization.py`, `contradictions.py`, `numerical_analytics.py`, `qa.py`, `evaluation.py` |
| **Orchestration & UI** | Stage coordination, collision-safe state tracking, index health caching, Streamlit UI | `intelligence/orchestration.py` (`LEDISOrchestrator`), `app.py`, `ui/dashboard.py` |

Additional architectural specifications and handover contracts are available in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/INTEGRATION_CONTRACT.md](docs/INTEGRATION_CONTRACT.md), [docs/HANDOVER.md](docs/HANDOVER.md), and [docs/B6_INTEGRATION_REPORT.md](docs/B6_INTEGRATION_REPORT.md).

---

## 5. Processing Workflow

1. **Collection Ingestion & Extraction**: Uploaded PDFs are staged in unique temporary slots (`_stage_uploaded_pdfs`), content-hashed (`sha256`), and processed in bounded page batches via `process_documents` (or recovered via `resume_collection`), persisting pages, tables, deterministic facts, chunks, coverage, and errors into `ledis.sqlite3`.
2. **Fact Extraction & Verification**: Streams processed pages via `SqliteCollectionReader`; optionally extracts contextual LLM facts (`extract_and_verify_facts`) and executes deterministic verification (`verify_collection_facts`), persisting `verified`, `unverified`, and `rejected` statuses paired with SHA-256 page hashes.
3. **Dual Search Index Build**: Builds collection-isolated SQLite FTS5 BM25 (`build_or_load_bm25_index`) and normalized FAISS `IndexFlatIP` (`build_or_load_vector_index`) indexes with deterministic `corpus_fingerprint` tracking.
4. **Summaries, Contradictions & Numerical Analytics**: Executes bounded hierarchical summarization (`summarize_collection`), SQLite-staged contradiction detection (`detect_contradictions`), and `Decimal`-exact numerical analytics (`analyze_numerical_facts`).
5. **Citation-Verified Q&A**: `LEDISOrchestrator.ask_question()` queries `HybridRetriever`, hydrates authoritative source pages, enforces bounded prompt construction, runs structured synthesis, and deterministically verifies citations, entity/value associations, numerical/date support, and conflict disclosure before returning `answered` or `insufficient_evidence`.

---

## 6. Technology Stack

| Category | Packages / Tools | Purpose |
| --- | --- | --- |
| **Language & Runtime** | Python 3.11+ (tested on Python 3.13), SQLite 3.38+ with FTS5 | Core runtime and WAL/STRICT persistence |
| **Validation & Contracts** | `pydantic>=2.10,<3` | Immutable `extra="forbid"` data schemas |
| **PDF, Tables & OCR** | `PyMuPDF`, `pdfplumber`, `pytesseract`, `Pillow`, Tesseract OCR binary | Native PDF parsing, table detection, OCR fallback |
| **AI & Vector Search** | `openai`, `faiss-cpu`, `numpy` | Chat completions, embeddings, exact inner-product search |
| **Dashboard & UI** | `streamlit`, `pandas` | Interactive 8-section dashboard and data tables |
| **Testing** | `pytest` | Foundation, intelligence, end-to-end, and AppTest suites |

---

## 7. Prerequisites

- **Python**: Python 3.11 or newer (`python3 --version`)
- **SQLite**: SQLite 3.38+ with JSON and FTS5 enabled (bundled with standard modern Python builds)
- **OpenAI API Account**: Required for live AI features (see [Section 9](#9-openai-api-configuration))
- **Tesseract OCR Engine** *(optional unless processing scanned PDFs)*: The Python `pytesseract` package requires the native Tesseract executable and English language data (`eng`):
  - **macOS (Homebrew)**:
    ```sh
    brew install tesseract
    ```
  - **Debian / Ubuntu**:
    ```sh
    sudo apt update && sudo apt install -y tesseract-ocr tesseract-ocr-eng
    tesseract --list-langs
    ```
  - **Windows**: Install Tesseract 5 via the [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html) and either add it to `PATH` or set `LEDIS_TESSERACT_CMD`.

---

## 8. Installation and Setup

### 1. Clone the repository

```sh
git clone https://github.com/SreeManas/kaya_hack.git
cd kaya_hack
```

### 2. Create and activate a virtual environment

- **macOS / Linux**:
  ```sh
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell)**:
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```

### 3. Install Python dependencies

```sh
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### 4. Initialize runtime directories and database (safe and repeatable)

```sh
python3 -m repository.database
```

Keep database paths (`LEDIS_DATABASE_PATH`), `data/uploads/`, `data/processed/`, and `data/indexes/` on local, non-cloud-synced storage to prevent SQLite WAL/lock conflicts.

---

## 9. OpenAI API Configuration

> [!IMPORTANT]
> **A valid OpenAI API key is mandatory to experience and test LEDIS's complete AI-powered workflow.**
>
> **Which features use the OpenAI API vs. offline execution:**
> - **Requires `OPENAI_API_KEY` (+ `LEDIS_OPENAI_MODEL`)**:
>   - Contextual LLM fact extraction (`extract_contextual_facts` / `extract_and_verify_facts`)
>   - OpenAI embedding generation & FAISS semantic vector indexing/search (`OpenAIEmbeddingService`, `VectorCollectionIndex`)
>   - AI-powered hierarchical summarization (`summarize_document`, `summarize_collection`)
>   - Contextual ambiguous-obligation contradiction adjudication and live natural-language Q&A (`answer_question`)
> - **Available offline (without an OpenAI API key)**:
>   - PDF ingestion, native/OCR text extraction, table extraction, and rule-based fact extraction (`core.pipeline`)
>   - Deterministic evidence verification (`verify_collection_facts`)
>   - SQLite FTS5 BM25 keyword indexing and search (`BM25CollectionIndex`)
>   - Deterministic numerical, temporal, and opposite-polarity contradiction detection (`detect_contradictions(..., llm=None)`)
>   - `Decimal` numerical analytics (`analyze_numerical_facts`)
>   - Offline 10-case Q&A evaluation benchmark (`run_default_evaluation`) and full mocked unit/integration test suites

### Step 1: Obtain an API key

Create or sign in to an account on the [OpenAI Platform](https://platform.openai.com/api-keys) and generate a new secret API key.

### Step 2: Create `.env` from `.env.example`

```sh
cp .env.example .env
```

Edit `.env` in the project root and set at minimum:

```dotenv
OPENAI_API_KEY=your_api_key_here
LEDIS_OPENAI_MODEL=gpt-4o-mini
```

You can also customize intelligence and budget parameters in `.env` (all defined in [.env.example](.env.example)):

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(unset)* | OpenAI API secret key (never commit or expose) |
| `LEDIS_OPENAI_MODEL` | *(unset)* | Default chat model for extraction, summarization, Q&A (e.g., `gpt-4o-mini`) |
| `LEDIS_OPENAI_TIMEOUT_SECONDS` | `30` | HTTP request timeout for OpenAI API calls |
| `LEDIS_OPENAI_MAX_CONCURRENCY` | `4` | Max concurrent OpenAI API requests per client |
| `LEDIS_EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model used by FAISS indexing |
| `LEDIS_EMBEDDING_DIMENSIONS` | *(model default)* | Optional explicit embedding vector dimension |
| `LEDIS_EMBEDDING_BATCH_SIZE` | `64` | Batch size for embedding API requests |
| `LEDIS_MAX_TOKENS_PER_COLLECTION` | `2000000` | Per-collection token budget (`0` disables limit) |
| `LEDIS_MAX_COST_USD_PER_COLLECTION` | *(unset)* | Optional USD spending cap per collection |
| `LEDIS_RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `LEDIS_VECTOR_RRF_WEIGHT` / `LEDIS_BM25_RRF_WEIGHT` | `1.0` / `1.0` | RRF weighting for vector and BM25 rankings |
| `LEDIS_DEFAULT_TOP_K` | `8` | Default number of retrieved evidence passages |

### Step 3: Load `.env` into your shell before launching

`Config.from_env()` reads variables from the active process environment (`os.environ`) rather than auto-loading `.env` files. Export `.env` in your terminal session prior to starting LEDIS:

- **macOS / Linux (`zsh` / `bash`)**:
  ```sh
  set -a
  source .env
  set +a
  ```
- **Windows (PowerShell)**:
  ```powershell
  Get-Content .env | ForEach-Object {
      if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
          [System.Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process')
      }
  }
  ```

> [!CAUTION]
> **Keep credentials private**: `.env`, `.env.*` (except `.env.example`), `.streamlit/secrets.toml`, `data/**`, and `*.sqlite3*` are excluded in `.gitignore`. Never commit API keys, uploaded PDFs, or runtime databases to Git.

---

## 10. Running the Application

With your virtual environment activated and environment variables exported:

```sh
streamlit run app.py
```

By default, Streamlit launches locally at `http://localhost:8501`.

If starting without `OPENAI_API_KEY`, the **System Status & Evaluation** section reports the missing API credentials explicitly, while deterministic verification, BM25 keyword search, contradiction detection, numerical analytics, and the offline evaluation benchmark remain usable.

---

## 11. Using the LEDIS Dashboard

The unified dashboard in `app.py` / `ui/dashboard.py` organizes workflows into eight sections in the sidebar:

1. **Overview**: Displays actual persisted collection counts, processed/failed pages, verified vs. unverified facts, indexed chunk/vector counts, contradictions, index stale warnings, and recent stage status.
2. **Document Collections**: Upload multiple PDFs into a new collection (each staged into an isolated slot preserving sanitized filenames), browse document/page extraction previews, inspect processing errors, and trigger `Resume / Retry Failed Pages`.
3. **Processing Monitor**: Execute `run_intelligence_pipeline` (with toggles for LLM stages, force rebuild, and analytics inclusion) and inspect per-stage statuses (`pending`, `running`, `completed`, `partial`, `failed`, `skipped`).
4. **Summary Explorer**: Browse collection executive claims, per-document summaries, exact verbatim citations, and the independent **Fact Ledger** filterable by verification status.
5. **Intelligent Q&A**: Ask natural-language questions over a collection across `hybrid`, `bm25`, or `vector` modes with `require_verified` controls, grounded citations, expandable retrieved evidence passages, conflict/stale warnings, refusal diagnostics, and token accounting.
6. **Numerical Analytics**: Inspect `Decimal`-accurate comparable metric summaries, ordered single-series period charts, period-over-period trends, MAD statistical outliers, and omitted-sum explanations.
7. **Contradiction Explorer**: Inspect side-by-side conflicting statements anchored to original document IDs, 1-based page numbers, periods, conditions, and verification statuses.
8. **System Status & Evaluation**: Check Python/PDF/Tesseract/FAISS/OpenAI readiness diagnostics (secrets redacted), index health, API usage totals, unresolved budget reservations, and run the 10-case offline B5 Q&A evaluation suite on demand.

---

## 12. Testing and Evaluation

### Run the Intelligence & End-to-End Suites (Offline, No API Key Required)

All intelligence, orchestration reliability, Q&A, evaluation, and Streamlit `AppTest` checks run deterministically offline using mocked LLM/embedding providers and temporary SQLite databases:

```sh
python3 -m pytest tests/test_intelligence_*.py tests/test_b6_end_to_end.py -q
```

Run focused subsystems:

```sh
# B6 integration & Streamlit AppTest scenarios
python3 -m pytest tests/test_b6_end_to_end.py -v

# B6 backend reliability, concurrency & lifecycle regression tests
python3 -m pytest tests/test_intelligence_orchestration_reliability.py -v

# B5 Q&A validation & offline 10-case evaluation suite
python3 -m pytest tests/test_intelligence_qa.py tests/test_intelligence_evaluation.py -v
```

### Run Foundation Tests

- **Non-PDF foundation tests** (config, database, repository, chunking, coverage, deterministic fact remediation):
  ```sh
  python3 -m pytest tests/test_chunking.py tests/test_config.py tests/test_coverage.py tests/test_database.py tests/test_fact_remediation.py tests/test_repository.py -q
  ```
- **Complete repository suite** (requires `PyMuPDF`, `pdfplumber`, Pillow, and `pytesseract` installed from `requirements.txt`):
  ```sh
  python3 -m pytest -q
  ```
- **Real Tesseract OCR integration tests** (auto-skips if the `tesseract` binary is unavailable):
  ```sh
  python3 -m pytest -m ocr_integration -rs
  ```

### Evaluation Harness Scope

`intelligence/evaluation.py` (`build_default_evaluation_dataset()` + `run_default_evaluation()`) provides a repeatable **10-case synthetic benchmark** covering direct factual, numerical, deadline, obligation/condition, multi-document, conflicting-value, insufficient-evidence, strict unverified-fact, failed-page, and similar-terminology scenarios. It deterministically computes `answer_success_rate`, `citation_precision`, `citation_validity_rate`, `evidence_grounding_rate`, `unsupported_answer_rate`, `correct_refusal_rate`, and `retrieval_recall_at_k` while separating automated grounding checks from semantic nuance that requires human review.

---

## 13. Project Structure

```text
.
├── app.py                              # Streamlit entry point launching ui.dashboard
├── core/                               # Developer A foundation configuration, models & sync pipeline
│   ├── config.py
│   ├── exceptions.py
│   ├── models.py
│   └── pipeline.py
├── engines/                            # Ingestion, PDF/OCR extraction, tables, rules & chunking
│   ├── chunking.py
│   ├── coverage.py
│   ├── extraction.py
│   ├── fact_preservation.py
│   ├── fact_rules.py
│   ├── ingestion.py
│   └── ocr.py
├── repository/                         # Foundation SQLite persistence & CollectionReader protocol
│   ├── contracts.py
│   ├── database.py
│   ├── schema.sql
│   └── sqlite.py
├── intelligence/                       # Developer B AI, retrieval, analytics, Q&A & orchestration
│   ├── __init__.py
│   ├── bm25_index.py
│   ├── config.py
│   ├── contradictions.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── fact_extraction.py
│   ├── hybrid_retrieval.py
│   ├── llm_client.py
│   ├── numerical_analytics.py
│   ├── orchestration.py
│   ├── qa.py
│   ├── schemas.py
│   ├── store.py
│   ├── summarization.py
│   ├── vector_index.py
│   └── verification.py
├── ui/                                 # Unified Streamlit dashboard sections
│   ├── __init__.py
│   └── dashboard.py
├── benchmarks/                         # Synthetic extraction, preservation, pipeline & scalability benchmarks
├── docs/                               # Architecture, contracts, handover, validation & B6 integration report
├── tests/                              # Foundation, intelligence, reliability & E2E test suites
├── .env.example                        # Supported environment variables reference
├── pytest.ini
└── requirements.txt
```

---

## 14. Requirements and Technical Considerations

- **OpenAI API Credentials for Full AI Execution**: Full contextual extraction, embeddings/FAISS indexing, hierarchical summarization, and live Q&A require an active `OPENAI_API_KEY` and `LEDIS_OPENAI_MODEL`. Offline deterministic workflows run cleanly without credentials.
- **PDF and Native OCR Tooling**: Parsing PDFs and scanned pages requires installing `PyMuPDF`, `pdfplumber`, `pytesseract`, and the OS-level `tesseract` executable with language packs (`eng`). `LEDISOrchestrator.startup_diagnostics()` checks availability at startup without blocking non-PDF analytics or UI rendering.
- **Complex PDF Table Extraction**: Table extraction (`pdfplumber`) is best-effort for standard grid/bordered PDF tables; irregular multi-page or borderless layouts can produce partial extractions, which LEDIS records with explicit page coverage warnings rather than silent omission.
- **Deterministic Verification vs. Semantic Entailment**: B3 and B5 deterministically verify page existence, verbatim quote presence, `Decimal` values/units, dates, entity/period co-location, and conflict disclosure without adding heavy NLI frameworks. Subtle logical inversions using identical vocabulary remain marked for human review.
- **Scope of Synthetic Benchmarks**: The offline Q&A benchmark (`10` cases) and synthetic extraction/fact-preservation benchmarks validate deterministic correctness and regressions on controlled fixtures; real-world accuracy depends on source PDF scan quality and domain terminology.
- **Hardware & Memory Footprint**: Chunk metadata, verification state, contradiction staging, and numerical analytics use disk-backed SQLite streaming, while `FAISS IndexFlatIP` holds collection vectors in RAM during search for exact inner-product similarity.

---

## 15. Future Enhancements

- Native cross-process advisory file locking on per-collection stage-status JSON files alongside atomic `os.replace`.
- Approximate nearest-neighbor FAISS index options (`IndexIVFFlat` / HNSW) for multi-million-chunk collections exceeding RAM bounds.
- Multi-currency normalization tables when explicit user-supplied FX rates and effective dates are provided.
- Domain-specific real-document benchmark datasets expanding beyond the 10-case synthetic offline evaluation suite.
