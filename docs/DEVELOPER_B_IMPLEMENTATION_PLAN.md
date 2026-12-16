# LEDIS — Developer B Implementation & Integration Plan

**Status:** Architecture & Implementation Blueprint (Analysis & Planning Only)  
**Scope:** Developer B ownership (`intelligence/`, `app.py`, AI dependencies, evaluation/tests, dashboard integration)  
**Constraint:** Zero modifications to Developer A's completed foundation (`core/`, `engines/`, `repository/`, `repository/schema.sql`, shared `core/models.py`).

---

## 1. Existing Repository Findings

Direct inspection of `core/`, `engines/`, `repository/`, `tests/`, and `docs/` confirms that Developer A's deterministic foundation (Sprints 0–7) is implemented and cleanly separated across orchestration, extraction, and persistence, with several important implementation details and contract nuances that Developer B must respect.

### 1.1 Verified Foundation State

- **Configuration (`core/config.py`)**:
  - `Config` is a frozen Pydantic v2 model with `ConfigDict(extra="forbid", frozen=True, validate_default=True)`.
  - `Config.from_env(env=None)` reads `OPENAI_API_KEY` into `openai_api_key: SecretStr | None` (`repr=False, exclude=True`) and `LEDIS_*` variables for all other fields (`LEDIS_DATABASE_PATH`, `LEDIS_UPLOAD_DIR`, `LEDIS_PROCESSED_DIR`, `LEDIS_INDEX_DIR`, `LEDIS_OPENAI_MODEL`, `LEDIS_OPENAI_TIMEOUT_SECONDS`, `LEDIS_OPENAI_MAX_CONCURRENCY`, etc.).
  - `.env` files are **not** loaded automatically; environment variables must be exported in the process environment.
  - Relative paths (`database_path`, `upload_dir`, `processed_dir`, `index_dir`) resolve relative to `core.config.ROOT` (`(ROOT / value.expanduser()).resolve()`).
  - `processed_dir` (`data/processed`) and `index_dir` (`data/indexes`) exist in `Config` and `.gitignore` (`data/**`) but are currently unused by Developer A's pipeline, reserving them cleanly for Developer B's intelligence artifacts and retrieval indexes.
- **Shared Contracts (`core/models.py`)**:
  - All records inherit from `Contract(BaseModel)` with `ConfigDict(extra="forbid", frozen=True)`.
  - Every citation-bearing record (`PageRecord`, `TableRecord`, `FactRecord`, `ChunkRecord`) inherits `PageSource(collection_id, document_id, page_number)` with strict 1-based `page_number >= 1`.
  - `FactRecord` supports open `extraction_method: NonBlank` (e.g., `"deterministic"` or `"llm"`) and `verification_status: Literal["unverified", "verified", "rejected"] = "unverified"`. All Developer A deterministic facts default to `"unverified"`.
  - `DocumentRecord` contains `(collection_id, document_id, source_path, page_count)` and does **not** carry `original_filename` or `pdf_metadata`; those are stored in `metadata.json` alongside `source.pdf` in `upload_dir` during `engines.ingestion._ingest_one()`.
- **Pipeline & Processing (`core/pipeline.py`, `engines/`)**:
  - `process_documents()` rejects blank or already-existing `collection_id`s (checked in both `upload_dir` via `sha256(collection_id)` and SQLite `collections`), ingests PDFs via SHA-256 content IDs, streams `iter_extraction_batches()` across a `spawn`-based `ProcessPoolExecutor`, runs `extract_facts()` and `chunk_pages()` per batch, and persists each page via `SqliteRepository.replace_page_bundles()`.
  - Workers in `engines/extraction.py` receive `config.model_copy(update={"openai_api_key": None})` and no SQLite connection.
  - `resume_collection()` recovers published snapshots via `recover_documents()` and selectively re-extracts pending (`status is None`), failed (`retry_failed=True`), and partial (`retry_partial=True`) pages.
  - `engines/chunking.py` generates page-local chunks (`chunk_size=1200`, `chunk_overlap=150`) **only** when `page.status == "processed"` and `page.text.strip()` is nonempty. Failed pages and blank pages emit zero chunks.
  - `engines/extraction.py` still runs `_read_tables()` per batch even if `_read_text()` marked a page `failed`; therefore, a failed page can occasionally have `TableRecord`s even when `PageRecord.text` is empty (`docs/INTEGRATION_CONTRACT.md`).
  - `engines/coverage.py` separates `EXTRACTION_ERROR_STAGES = frozenset({"document", "worker", "native", "tables", "ocr"})` from `ingestion` and `fact_preservation` errors. `summarize_coverage()` computes `full_pages`, `partial_pages`, `document_errors`, and coverage rates without double-counting.
- **Persistence (`repository/schema.sql`, `repository/database.py`, `repository/sqlite.py`, `repository/contracts.py`)**:
  - SQLite runs in WAL mode with `STRICT` tables, connection-local `PRAGMA foreign_keys = ON` enforced in `_connect()`, and `_WRITER_LOCK` + `BEGIN IMMEDIATE` for single-writer transactions.
  - `SqliteCollectionReader` implements `CollectionReader` and streams rows in 256-row cursor batches (`_stream()`), closing each connection via `contextlib.closing`.
- **Current Environment Verification**:
  - `docs/FOUNDATION_AUDIT_REPORT.md` records `220 passed, 0 failed, 0 skipped` on Developer A's handover environment.
  - In the current local Python 3.13.2 environment (`requirements.txt` not yet installed with PDF/AI libs), running the 5 non-PDF test suites (`tests/test_config.py`, `tests/test_coverage.py`, `tests/test_database.py`, `tests/test_repository.py`, `tests/test_chunking.py`) yielded `38 passed in 0.09s`, while 8 PDF-dependent test modules failed collection on missing `pymupdf`/`pdfplumber`.

### 1.2 Documentation vs. Code Observations & Identified Contract Gaps

1. **Minor documentation lag in `docs/INTEGRATION_CONTRACT.md`**: Lines 512–514 still state that no concrete SQLite reader is implemented yet, whereas `repository/sqlite.py` (`SqliteCollectionReader`) and `docs/HANDOVER.md` confirm it is fully implemented and tested (`tests/test_developer_b_handover.py`).
2. **Deferred `FactLocation` persistence (`P2-02`)**: Character offsets (`start`, `end`, `native_span`) and table coordinates (`table_id`, `row`, `column`) returned in `FactExtractionResult.locations` are **not** stored in SQLite (`facts` table has no offset/table-coordinate columns). Developer B can reconstruct evidence snippets using `reader.get_page(fact.document_id, fact.page_number)` and `reader.iter_tables(document_id=fact.document_id)`.
3. **Genuine Integration Blockers / Contract Gaps (Flagged — Do Not Modify Developer A Code)**:
   - **Blocker G1 — No `list_collections()` API**: `CollectionReader` (`repository/contracts.py`) is bound to a single `collection_id`, and `SqliteRepository` exposes no method to enumerate existing collections in `ledis.sqlite3`. **Impact**: The Streamlit dashboard requires a collection selector across persisted runs. **Developer B Mitigation (no A-module edits)**: Read `SELECT collection_id, created_at FROM collections ORDER BY created_at DESC, collection_id ASC` using a dedicated read-only helper calling `repository.database._connect(cfg.database_path)` (after checking DB existence / `initialize_database`), while flagging `list_collections()` for future Developer A addition to `SqliteRepository`.
   - **Blocker G2 — No incremental write/update path for `facts.verification_status` or LLM `FactRecord`s in `ledis.sqlite3`**: `SqliteRepository` only supports page-level replacement (`replace_page_bundles`), which deletes and replaces `extracted_tables`, `facts`, `chunks`, and `processing_errors` for a page together, and `CollectionReader` is strictly read-only. Calling `replace_page_bundles` from `intelligence/` would violate ownership boundaries and risk clobbering Developer A's page state. **Impact**: Developer B cannot mutate `facts.verification_status` or insert `extraction_method="llm"` facts into `ledis.sqlite3` without Developer A adding `update_fact_verifications()` / `upsert_intelligence_facts()` (or dedicated intelligence tables in `schema.sql`). **Developer B Mitigation (no A-module edits)**: Maintain an **intelligence-owned persistence store** (`IntelligenceStore`) in `cfg.processed_dir / "intelligence.sqlite3"` (with its own schema, `_WRITER_LOCK`, WAL mode, and foreign keys) keyed by `(collection_id, document_id, page_number, fact_id)`. When reading facts for UI/analytics/Q&A, overlay verification updates onto Developer A's `FactRecord`s (via `model_copy(update={"verification_status": ...})`) and merge persisted LLM-extracted `FactRecord`s, automatically invalidating cached AI outputs whenever a page's underlying text/fact fingerprint changes (e.g., after `resume_collection()`).
   - **Blocker G3 — `Config` `extra="forbid"`**: `core.config.Config` does not include `openai_embedding_model`, `openai_max_retries`, `openai_max_cost_usd`, or retrieval hyperparameters (`rrf_k`, `top_k`). **Developer B Mitigation**: Define `IntelligenceConfig(Contract)` in `intelligence/config.py` that wraps/reads from `core.config.Config` and parses additional `LEDIS_*` environment variables with safe defaults.
   - **Blocker G4 — `DocumentRecord` lacks display filename**: `DocumentRecord` only holds `document_id` (SHA-256) and `source_path`. **Developer B Mitigation**: Resolve display metadata cleanly from `Path(doc.source_path).with_name("metadata.json")` (falling back to `Path(doc.source_path).name` or `doc.document_id[:12]`).

---

## 2. Confirmed Integration Interfaces

All integration between Developer B (`intelligence/`, `app.py`) and Developer A's foundation uses these verified public interfaces:

| Layer | Symbol / Module | Signature / Contract | Developer B Usage |
| --- | --- | --- | --- |
| **Config** | `core.config.Config` | `Config.from_env(env=None) -> Config` | Primary settings (`database_path`, `upload_dir`, `processed_dir`, `index_dir`, `openai_api_key`, `openai_model`, `openai_timeout_seconds`, `openai_max_concurrency`) |
| **Pipeline** | `core.pipeline.process_documents` | `(file_paths, *, collection_id=None, config=None) -> PipelineResult` | Triggered by Dashboard upload workflow (guarded against Streamlit/spawn re-entry) |
| **Pipeline** | `core.pipeline.resume_collection` | `(collection_id, *, retry_failed=True, retry_partial=False, config=None) -> PipelineResult` | Triggered by Dashboard recovery workflow for failed/partial/pending pages |
| **DB Init** | `repository.database.initialize_database` | `(config=None) -> Path` | Ensure SQLite DB and schema exist on app startup before querying collections |
| **Reader Protocol** | `repository.contracts.CollectionReader` | Protocol (`collection_id`, `iter_documents`, `iter_pages`, `get_page`, `iter_tables`, `iter_facts`, `iter_chunks`, `iter_errors`, `get_coverage`) | Type annotation for **all** `intelligence/` consumers to enable mock/in-memory testing |
| **SQLite Reader** | `repository.sqlite.SqliteCollectionReader` | `(collection_id: str, *, config: Config | None = None)` | Concrete read-only streaming implementation in production & integration tests |
| **Coverage** | `engines.coverage.summarize_coverage` | `(documents, pages, errors=()) -> CoverageSummary` | Compute `full_pages`, `partial_pages`, `document_errors`, and coverage rates |
| **Coverage** | `engines.coverage.EXTRACTION_ERROR_STAGES` | `frozenset({"document", "worker", "native", "tables", "ocr"})` | Distinguish extraction partial-page failures from ingestion/fact errors |
| **Models** | `core.models.*` | `DocumentRecord`, `PageRecord`, `TableRecord`, `FactRecord`, `ChunkRecord`, `ProcessingError`, `ProcessingCoverage`, `PipelineResult` | Immutable data exchange contracts; never mutated or subclassed into `repository` |

### 2.1 Foundation Compatibility Rules (Section 4.A)

1. **Configuration initialization**: Always load `core_cfg = Config.from_env()` once at the application/CLI entrypoint and construct `ai_cfg = IntelligenceConfig.from_core(core_cfg)`. Never pass `openai_api_key` into `engines.extraction` or log `repr(SecretStr)` / raw key strings.
2. **Streaming collection access**: Instantiate `reader: CollectionReader = SqliteCollectionReader(collection_id, config=core_cfg)`. Consume `iter_documents()`, `iter_pages(document_id=...)`, `iter_tables(document_id=...)`, `iter_facts(document_id=...)`, `iter_chunks(document_id=...)`, and `iter_errors()` lazily in generators/batches—never materialize `[p for p in reader.iter_pages()]` for large corpora when streaming suffices.
3. **Source page retrieval for citations**: Every chunk hit (`ChunkRecord`), table hit (`TableRecord`), fact (`FactRecord`), summary claim, contradiction, and Q&A citation resolves its source text via `reader.get_page(document_id, page_number)` (handling `KeyError` defensively if data is absent).
4. **Failed & partial page handling**:
   - Pages with `status == "failed"` have no chunks and may have empty text (`text == ""`). Never omit them from coverage reporting or pretend a collection is "100% analyzed" when `pages_failed > 0`, `pages_pending > 0`, or `documents_without_page_count > 0`.
   - Join `reader.iter_errors()` on `(collection_id, document_id, page_number)` with `stage in EXTRACTION_ERROR_STAGES` to identify `partial` pages (e.g., OCR failed on a mixed page, or `pdfplumber` table extraction failed while native text succeeded). Surface a badge/warning wherever partial pages contribute evidence.
   - If a failed page still produced `TableRecord`s, allow `intelligence/` to inspect/index those tables with an explicit `"partial/failed page table-only"` warning.
5. **Identifier preservation**: All indexes, caches, intelligence tables, and UI links preserve `(collection_id, document_id, page_number)` verbatim. `page_number` is always the original 1-based PDF page index—never renumbered after skipping blank/failed pages.

---

## 3. Proposed Intelligence Module Architecture

LEDIS remains a **single-server modular monolith** using direct Python calls and the official `openai` SDK (`AsyncOpenAI`), `faiss-cpu`, `rank-bm25`, `pandas`, `plotly`, and `streamlit`. No LangGraph, multi-agent orchestration, Celery, Redis, or microservices are introduced.

### 3.1 Package Layout

```text
intelligence/
├── __init__.py              # Public facade exports for app.py and tests
├── config.py                # IntelligenceConfig (wraps core.config.Config + AI/retrieval env vars)
├── schemas.py               # Pydantic v2 contracts for AI outputs, indexes, citations, Q&A, analytics
├── store.py                 # IntelligenceStore (SQLite in processed_dir) + read-only collection listing
├── llm.py                   # LLMClient protocol, OpenAIClient (AsyncOpenAI), retries, rate limits, cost tracker
├── embeddings.py            # Batched async embedding generation, L2 normalization, chunk/table text preparation
├── vector_index.py          # Per-collection FAISS IndexFlatIP persistence, incremental/full build, metadata filtering
├── keyword_index.py         # Per-collection BM25Okapi persistence, domain tokenizer, metadata filtering
├── retrieval.py             # Hybrid RRF fusion, metadata filtering, deduplication, PageRecord citation hydration
├── fact_extraction.py       # Bounded async LLM contextual fact extraction + verbatim substring grounding
├── verification.py          # Deterministic + LLM evidence verification against PageRecord/TableRecord
├── summarization.py         # Bounded map-reduce hierarchical summarization with verified page citations
├── contradictions.py        # Candidate grouping + LLM contradiction adjudication (conditions/units/periods aware)
├── analytics.py             # Decimal-safe pandas aggregations & Plotly figures (unit- & condition-isolated)
├── qa.py                    # Evidence-grounded Q&A pipeline with citation verification & refusal logic
├── evaluation.py            # Offline & benchmark metrics (P/R, Citation Acc, Support Acc, Recall@K/MRR, latency)
└── dashboard/               # Modular Streamlit UI components imported by app.py
    ├── __init__.py
    ├── state.py             # Config/reader caching, collection discovery, safe pipeline trigger wrappers
    ├── sidebar.py           # Collection switcher, PDF upload, resume_collection, AI build triggers
    ├── overview_tab.py      # CoverageSummary, full/partial/failed/pending metrics, error stage breakdown
    ├── summaries_tab.py     # Collection & document hierarchical summaries + citation jump links
    ├── facts_tab.py         # Merged deterministic + LLM facts, verification status filter & verification trigger
    ├── contradictions_tab.py# Side-by-side contradiction cards with verbatim evidence & page citations
    ├── analytics_tab.py     # Unit-isolated Plotly charts, conditional/range fact separation, table view
    └── qa_tab.py            # Evidence-grounded Q&A chat + inline Source Page Inspector (PageRecord & TableRecord)
```

### 3.2 Design Details Across Core Subsystems

#### A. OpenAI SDK Integration & Concurrency (`intelligence/llm.py`)
- **Abstraction**: Define `LLMClient` (`typing.Protocol`) with `complete_structured(...)` and `embed_texts(...)`. `OpenAIClient` wraps `openai.AsyncOpenAI(api_key=..., timeout=cfg.openai_timeout_seconds, max_retries=0)` (implementing explicit, deterministic backoff/jitter so retry telemetry and rate-limit hooks are testable and controllable). Provide a synchronous bridge `run_coro()` safe under Streamlit's event-loop environment (detects running loop and executes in a worker thread if needed, otherwise `asyncio.run`).
- **Structured Output**: Use `client.beta.chat.completions.parse(..., response_format=SchemaModel)` (or `client.responses.parse` depending on pinned `openai` SDK minor version) with strict Pydantic v2 models (`ConfigDict(extra="forbid")`), falling back to JSON-mode + `SchemaModel.model_validate_json()` if a model endpoint rejects strict `json_schema`.
- **Bounded Concurrency & Rate Limits**:
  - Single `asyncio.Semaphore(cfg.openai_max_concurrency)` (default `4`) bounds simultaneous in-flight API calls.
  - Exponential backoff with full jitter (`min(max_backoff, base * 2**attempt) * uniform(0.5, 1.0)`) on `openai.RateLimitError` (honoring `Retry-After` response header when present), `openai.APITimeoutError`, `openai.APIConnectionError`, and 5xx `openai.APIStatusError`. Non-retryable 4xx (`AuthenticationError`, `BadRequestError`, `PermissionDeniedError`) fail fast with redacted error messages.
- **Cost & Token Management**:
  - Every response captures `TokenUsage(prompt_tokens, completion_tokens, total_tokens, model, estimated_cost_usd)` into a thread-safe `CostTracker`.
  - Pre-flight collection budget check (`max_tokens_per_collection` / `max_cost_usd_per_collection` in `IntelligenceConfig`) prevents runaway spend on 1,000+ page runs.
  - Content-hash caching in `IntelligenceStore`: unchanged pages/chunks skip redundant LLM/embedding calls on re-runs.
  - **API Key Safety**: `openai_api_key` is read solely via `core_cfg.openai_api_key.get_secret_value()` inside `OpenAIClient.__init__`, never stored in `IntelligenceStore`, never serialized to logs, never placed in `st.session_state` plain text, and redacted if present in exception messages.

#### B. Hybrid Retrieval Architecture (`embeddings.py`, `vector_index.py`, `keyword_index.py`, `retrieval.py`)
- **Indexing Units**:
  1. Primary units: All `ChunkRecord`s streamed from `reader.iter_chunks()`.
  2. Secondary table units: Serialized `TableRecord` rows from `reader.iter_tables()` (formatted deterministically as `"Table (p.<page_number>): <header> | <row>"` with `source_type="table"`, `source_id=table_id`) so tabular data missed/garbled in flattened PDF text remains retrievable.
- **Vector Search (`vector_index.py`)**:
  - Generate `float32` embeddings in batches (`embedding_batch_size=64`, bounded async concurrency), L2-normalize vectors (`faiss.normalize_L2`), and store in `faiss.IndexIDMap2(faiss.IndexFlatIP(dim))` keyed by deterministic `int64` hash/ordinal mapped to metadata in `metadata.jsonl`.
- **Keyword Search (`keyword_index.py`)**:
  - `rank_bm25.BM25Okapi` over a financial/legal-aware tokenizer that preserves currency tokens (`₹1,250`, `USD`, `%`, `bps`), hyphenated periods (`FY2024-25`), and exact identifiers while lowercasing normal words.
- **Reciprocal Rank Fusion (`retrieval.py`)**:
  - Fetch `top_k_candidates = max(top_k * 4, 40)` from both FAISS and BM25 (applying metadata filters before/during scoring).
  - Combine with RRF:
    $$\text{RRF}(u) = \sum_{m \in \{\text{vector}, \text{bm25}\}} \frac{w_m}{k + \text{rank}_m(u)}, \quad k = 60$$
    with deterministic tie-breaking on `(document_id, page_number, source_id)`.
- **Metadata Filtering & Collection Isolation**:
  - Supported filters (`RetrievalFilter`): `document_ids: tuple[str, ...] | None`, `page_range: tuple[int, int] | None`, `source_types: tuple[Literal["chunk", "table"], ...] | None`, `extraction_methods: tuple[str, ...] | None`.
  - Each collection's indexes live strictly under `cfg.index_dir / sha256(collection_id) /` (`vector.faiss`, `bm25.pkl`, `corpus_meta.jsonl`, `manifest.json`). Cross-collection querying is impossible by construction, and retrieval verifies `hit.collection_id == reader.collection_id`.
- **Persistence & Rebuild Strategy**:
  - `manifest.json` records `collection_id`, `embedding_model`, `dimension`, `item_count`, and `corpus_fingerprint` (SHA-256 over sorted `(source_id, sha256(text))`).
  - On load, compare `manifest.json` against live `CollectionReader` fingerprint; if stale (e.g., after `resume_collection()` repaired failed pages) or embedding model changed, mark index stale in UI and rebuild atomically into a temp directory before `os.replace()`.

#### C. Intelligence Modules (Responsibilities 1–10)
1. **Contextual Fact Extraction (`fact_extraction.py`)**:
   - Processes processed pages in bounded batches (e.g., 3–5 pages or ≤6,000 chars per LLM call, skipping blank pages and pages already extracted with matching `page_fingerprint`).
   - Extracts qualitative obligations, covenants, entities (`entity`), and complex multi-line numerical facts missed by regex.
   - Enforces **strict grounding**: `evidence_text` returned by the LLM must match verbatim (or whitespace-normalized exact substring) inside `PageRecord.text` or one of the page's `TableRecord.rows`; ungrounded candidates are rejected at the boundary.
   - Emits `FactRecord(..., extraction_method="llm", verification_status="unverified")` persisted in `IntelligenceStore`.
2. **Embedding Generation (`embeddings.py`)**: Streams chunks/tables in batches, tracks token usage, caches embeddings by `(source_id, text_hash, embedding_model)` so rebuilds reuse unchanged embeddings.
3. **Vector Search (`vector_index.py`)**: FAISS cosine similarity search with metadata pre/post-filtering.
4. **Keyword Search (`keyword_index.py`)**: BM25Okapi exact lexical search for figures, identifiers, clauses, and rare terms.
5. **Hybrid Retrieval (`retrieval.py`)**: RRF fusion + `reader.get_page()` hydration + partial-page warning attachment.
6. **Hierarchical Summarization (`summarization.py`)**:
   - **Level 1 (Section/Page-batch)**: Groups consecutive processed pages (e.g., 5–10 pages or ≤8,000 chars per call, bounded concurrency) into structured section summaries where every claim carries `(document_id, page_number, evidence_quote)`. Never sends an entire 1,000-page collection in one request.
   - **Level 2 (Document)**: Synthesizes Level 1 summaries per `document_id` preserving all page citations.
   - **Level 3 (Collection)**: Synthesizes Document summaries into an executive summary + explicit **Coverage & Gap Banner** derived from `summarize_coverage()` (reporting failed, partial, and pending pages).
7. **Contradiction Detection (`contradictions.py`)**:
   - **Numerical candidate pairing**: Streams facts (excluding `rejected`), normalizes grouping keys `(canonical_metric, canonical_entity, unit_family, period)`. Flags pairs only when values disagree **and** `condition` / ranges do not reconcile them (e.g., `"at least 25 MW"` vs `"30 MW"` is consistent, whereas `"must not exceed 5%"` vs `"8%"` for the same metric/entity/period is a conflict; different units or periods are not auto-flagged without explicit conversion/overlap).
   - **Semantic claim contradiction**: Clusters high-similarity chunks/LLM qualitative facts across documents/pages via vector similarity, then uses bounded LLM adjudication to classify `contradiction | consistent | different_scope` with verbatim quotes from both sides.
8. **Evidence Verification (`verification.py`)**:
   - Deterministic tier: checks exact/whitespace-normalized presence of `raw_value` and `evidence_text` on `reader.get_page(fact.document_id, fact.page_number).text` or `TableRecord.rows`, and validates `Decimal(normalized_value)` consistency with `raw_value` + `unit` + `condition`.
   - LLM tier (optional / targeted for `"llm"` facts or disputed/ambiguous facts): checks entailment of `(metric, entity, raw_value, unit, period, condition)` given the full `PageRecord.text` + page tables.
   - Records `VerificationOutcome(fact_id, status: Literal["verified", "rejected", "unverified"], method, rationale, checked_page_hash)` in `IntelligenceStore`.
9. **Numerical Analytics (`analytics.py`)**:
   - Streams merged facts (`reader.iter_facts()` + `IntelligenceStore` verification overlay + LLM facts).
   - **Strict safety invariants**:
     - Excludes `verification_status == "rejected"`.
     - Displays and filters `verified` vs `unverified` explicitly (never labels unverified facts as verified).
     - Never aggregates across incompatible `unit`s or missing `unit`s (no implicit currency conversion).
     - Separates **exact scalars** (`condition is None` and `".." not in normalized_value`) from **qualified thresholds/approximations** (`condition is not None`) and **ranges** (`".." in normalized_value`).
     - Uses `decimal.Decimal` for totals/means/deltas before converting to `float` for `pandas`/`plotly`.
10. **Intelligent Q&A (`qa.py`)**:
    - Retrieves top-K hybrid evidence (`retrieval.py`) + targeted structured facts (`iter_facts` matched on query terms/metrics/entities).
    - Synthesizes an answer with structured inline citations (`claim_text`, `document_id`, `page_number`, `quote`).
    - Runs lightweight citation verification: confirms every cited `(document_id, page_number)` exists in `reader`, confirms cited quotes/numbers are supported by `reader.get_page()`, and returns an explicit `"insufficient_evidence"` state (mentioning relevant failed/pending pages if applicable) when evidence is missing.

---

## 4. Data Flow Between Developer A and Developer B

```mermaid
flowchart LR
    subgraph DevA["Developer A Foundation (Read-Only to B)"]
        PDF["PDF Inputs"] --> ING["engines.ingestion\n(source.pdf + metadata.json)"]
        ING --> PIPE["core.pipeline\nprocess_documents / resume_collection"]
        PIPE --> SQL["ledis.sqlite3\n(collections, documents, pages,\nextracted_tables, facts, chunks,\nprocessing_errors)"]
        SQL --> RDR["repository.sqlite\nSqliteCollectionReader\n(CollectionReader Protocol)"]
        COV["engines.coverage\nsummarize_coverage"]
    end

    subgraph DevB["Developer B Intelligence & Dashboard"]
        RDR -->|stream pages, tables, facts, chunks, errors| COV
        RDR -->|stream chunks & tables| EMB["embeddings.py\n+ OpenAIClient"]
        EMB --> VEC["vector_index.py\n(data/indexes/<col_hash>/vector.faiss)"]
        RDR -->|stream chunks & tables| BM25["keyword_index.py\n(data/indexes/<col_hash>/bm25.pkl)"]
        VEC --> RET["retrieval.py\n(RRF + get_page hydration)"]
        BM25 --> RET
        RDR -->|stream processed pages| FACTB["fact_extraction.py\n(LLM contextual facts)"]
        RDR -->|stream pages & facts| VER["verification.py\n(against get_page)"]
        RDR -->|stream pages| SUM["summarization.py\n(bounded map-reduce)"]
        FACTB --> ISTORE["store.py\nIntelligenceStore\n(data/processed/intelligence.sqlite3)"]
        VER --> ISTORE
        SUM --> ISTORE
        ISTORE --> CON["contradictions.py"]
        ISTORE --> ANA["analytics.py\n(pandas + plotly)"]
        RET --> QA["qa.py\n(grounded Q&A + verifier)"]
        ISTORE --> QA
        COV --> UI["app.py + intelligence/dashboard/"]
        SUM --> UI
        ANA --> UI
        CON --> UI
        QA --> UI
        RDR -->|get_page citation lookup| UI
    end
```

---

## 5. Module Dependencies

Strict acyclic dependency hierarchy (no circular imports, zero imports from `intelligence/` or `app.py` inside `core/`, `engines/`, or `repository/`):

- **Allowed Developer A imports inside `intelligence/`**:
  - `core.config.Config`
  - `core.models` (`ChunkRecord`, `Contract`, `Count`, `DocumentRecord`, `FactRecord`, `NonBlank`, `PageNumber`, `PageRecord`, `PageSource`, `PipelineResult`, `ProcessingCoverage`, `ProcessingError`, `TableRecord`)
  - `core.pipeline` (`process_documents`, `resume_collection` — invoked only from `intelligence/dashboard/state.py` / `app.py` guarded callbacks)
  - `engines.coverage` (`CoverageSummary`, `EXTRACTION_ERROR_STAGES`, `summarize_coverage`)
  - `repository.contracts.CollectionReader` (primary interface for all `intelligence/` modules)
  - `repository.database` (`_connect`, `initialize_database` — only in `intelligence/store.py` for read-only collection listing / DB bootstrap)
  - `repository.sqlite.SqliteCollectionReader` (instantiated in `app.py` / `dashboard/state.py` / CLI / integration tests)
- **Internal `intelligence/` dependency DAG**:
  - Tier 0 (no internal `intelligence` deps): `config.py`, `schemas.py`
  - Tier 1 (depends on Tier 0 + `core`/`repository`): `store.py`, `llm.py`
  - Tier 2 (depends on Tier 0–1): `embeddings.py`, `keyword_index.py`, `verification.py`, `analytics.py`
  - Tier 3 (depends on Tier 0–2): `vector_index.py`, `fact_extraction.py`, `summarization.py`
  - Tier 4 (depends on Tier 0–3): `retrieval.py`, `contradictions.py`
  - Tier 5 (depends on Tier 0–4): `qa.py`, `evaluation.py`
  - Tier 6 (depends on Tier 0–5 + `core.pipeline` + `SqliteCollectionReader`): `intelligence/dashboard/*`, `app.py`

---

## 6. Public Function Signatures

All public functions use explicit type hints, keyword-only options where appropriate, and accept `CollectionReader` + `LLMClient` for deterministic dependency injection in tests.

```python
# intelligence/config.py
class IntelligenceConfig(Contract):
    core: Config
    embedding_model: str = "text-embedding-3-small"
    embedding_batch_size: int = 64
    llm_max_retries: int = 4
    llm_base_backoff_seconds: float = 1.0
    llm_max_backoff_seconds: float = 30.0
    max_tokens_per_collection: int = 2_000_000
    max_cost_usd_per_collection: float | None = None
    rrf_k: int = 60
    default_top_k: int = 8

    @classmethod
    def from_core(cls, core: Config, env: Mapping[str, str] | None = None) -> "IntelligenceConfig": ...

# intelligence/store.py
def list_collections(config: Config | None = None) -> tuple[CollectionSummary, ...]: ...
def get_document_display_metadata(doc: DocumentRecord) -> DocumentDisplayInfo: ...

class IntelligenceStore:
    def __init__(self, config: Config | None = None) -> None: ...
    def save_verifications(self, collection_id: str, outcomes: Iterable[VerificationOutcome]) -> None: ...
    def get_verifications(self, collection_id: str) -> dict[str, VerificationOutcome]: ...
    def save_llm_facts(self, collection_id: str, facts: Iterable[FactRecord]) -> None: ...
    def iter_merged_facts(self, reader: CollectionReader, *, document_id: str | None = None, include_rejected: bool = True) -> Iterator[FactRecord]: ...
    def save_summary(self, summary: CollectionSummaryReport) -> None: ...
    def get_summary(self, collection_id: str) -> CollectionSummaryReport | None: ...
    def save_contradictions(self, report: ContradictionReport) -> None: ...
    def get_contradictions(self, collection_id: str) -> ContradictionReport | None: ...

# intelligence/llm.py
class LLMClient(Protocol):
    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        model: str | None = None,
        temperature: float = 0.0,
    ) -> StructuredLLMResult[TModel]: ...

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        model: str | None = None,
    ) -> EmbeddingBatchResult: ...

# intelligence/embeddings.py
async def generate_embeddings(
    items: Sequence[IndexableUnit],
    llm: LLMClient,
    config: IntelligenceConfig,
) -> tuple[np.ndarray, TokenUsage]: ...

# intelligence/vector_index.py & intelligence/keyword_index.py
def build_or_load_vector_index(
    reader: CollectionReader, llm: LLMClient, config: IntelligenceConfig, *, force_rebuild: bool = False
) -> VectorIndexHandle: ...
def search_vector_index(
    handle: VectorIndexHandle, query_vector: np.ndarray, *, top_k: int = 20, filters: RetrievalFilter | None = None
) -> list[ScoredHit]: ...

def build_or_load_keyword_index(
    reader: CollectionReader, config: IntelligenceConfig, *, force_rebuild: bool = False
) -> KeywordIndexHandle: ...
def search_keyword_index(
    handle: KeywordIndexHandle, query: str, *, top_k: int = 20, filters: RetrievalFilter | None = None
) -> list[ScoredHit]: ...

# intelligence/retrieval.py
def retrieve_evidence(
    query: str,
    reader: CollectionReader,
    llm: LLMClient,
    config: IntelligenceConfig,
    *,
    top_k: int = 8,
    filters: RetrievalFilter | None = None,
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
) -> RetrievalResult: ...

# intelligence/fact_extraction.py
def extract_contextual_facts(
    reader: CollectionReader,
    llm: LLMClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    document_id: str | None = None,
    force_rebuild: bool = False,
) -> ContextualFactResult: ...

# intelligence/verification.py
def verify_collection_facts(
    reader: CollectionReader,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    llm: LLMClient | None = None,
    use_llm_for_ambiguous: bool = False,
    document_id: str | None = None,
) -> VerificationBatchResult: ...

# intelligence/summarization.py
def summarize_collection(
    reader: CollectionReader,
    llm: LLMClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    force_rebuild: bool = False,
) -> CollectionSummaryReport: ...

# intelligence/contradictions.py
def detect_contradictions(
    reader: CollectionReader,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    llm: LLMClient | None = None,
    force_rebuild: bool = False,
) -> ContradictionReport: ...

# intelligence/analytics.py
def build_numerical_summary(
    reader: CollectionReader,
    store: IntelligenceStore,
    *,
    include_unverified: bool = True,
    document_id: str | None = None,
) -> NumericalAnalyticsReport: ...

def create_metric_chart(
    report: NumericalAnalyticsReport,
    *,
    metric: str,
    unit: str,
) -> "plotly.graph_objects.Figure": ...

# intelligence/qa.py
def answer_question(
    question: str,
    reader: CollectionReader,
    llm: LLMClient,
    store: IntelligenceStore,
    config: IntelligenceConfig,
    *,
    top_k: int = 8,
    filters: RetrievalFilter | None = None,
) -> QAResponse: ...
```

---

## 7. Data Schemas

### 7.1 Pydantic v2 Intelligence Contracts (`intelligence/schemas.py`)

All models inherit from `core.models.Contract` (`extra="forbid", frozen=True`) so invalid fields are rejected and identifiers remain immutable:

- **`TokenUsage`**: `prompt_tokens: Count`, `completion_tokens: Count`, `total_tokens: Count`, `estimated_cost_usd: float = 0.0`, `model: NonBlank`.
- **`CollectionSummary`**: `collection_id: NonBlank`, `created_at: str`, `documents_total: Count | None = None`, `pages_processed: Count | None = None`, `pages_failed: Count | None = None`.
- **`DocumentDisplayInfo`**: `collection_id: NonBlank`, `document_id: NonBlank`, `display_name: NonBlank`, `page_count: Count | None`, `size_bytes: Count | None = None`.
- **`IndexableUnit`**: `collection_id: NonBlank`, `document_id: NonBlank`, `page_number: PageNumber`, `source_id: NonBlank` (`chunk_id` or `table_id`), `source_type: Literal["chunk", "table"]`, `text: NonBlank`, `extraction_method: NonBlank | None = None`, `is_partial_page: bool = False`.
- **`RetrievalFilter`**: `document_ids: tuple[NonBlank, ...] | None = None`, `min_page: PageNumber | None = None`, `max_page: PageNumber | None = None`, `source_types: tuple[Literal["chunk", "table"], ...] | None = None`.
- **`RetrievedEvidence`**: `collection_id: NonBlank`, `document_id: NonBlank`, `page_number: PageNumber`, `source_id: NonBlank`, `source_type: Literal["chunk", "table"]`, `snippet: NonBlank`, `page_text: str`, `rrf_score: float`, `vector_rank: int | None = None`, `bm25_rank: int | None = None`, `is_partial_page: bool = False`, `page_status: Literal["processed", "failed"]`.
- **`RetrievalResult`**: `collection_id: NonBlank`, `query: NonBlank`, `hits: tuple[RetrievedEvidence, ...]`, `index_stale: bool = False`, `corpus_fingerprint: NonBlank`.
- **`VerificationOutcome`**: `collection_id: NonBlank`, `document_id: NonBlank`, `page_number: PageNumber`, `fact_id: NonBlank`, `status: Literal["unverified", "verified", "rejected"]`, `method: Literal["deterministic_check", "llm_check"]`, `rationale: NonBlank`, `page_hash: NonBlank`.
- **`CitationRef`**: `collection_id: NonBlank`, `document_id: NonBlank`, `page_number: PageNumber`, `quote: NonBlank`, `verified_on_page: bool`.
- **`SummaryClaim`**: `text: NonBlank`, `citations: tuple[CitationRef, ...]`.
- **`DocumentSummary`**: `collection_id: NonBlank`, `document_id: NonBlank`, `display_name: NonBlank`, `claims: tuple[SummaryClaim, ...]`, `coverage_note: str`.
- **`CollectionSummaryReport`**: `collection_id: NonBlank`, `corpus_fingerprint: NonBlank`, `coverage: ProcessingCoverage`, `coverage_summary: CoverageSummary`, `executive_claims: tuple[SummaryClaim, ...]`, `documents: tuple[DocumentSummary, ...]`, `usage: TokenUsage | None = None`.
- **`ContradictionSide`**: `document_id: NonBlank`, `page_number: PageNumber`, `fact_id: NonBlank | None = None`, `claim: NonBlank`, `evidence_text: NonBlank`, `raw_value: str | None = None`, `normalized_value: str | None = None`, `unit: str | None = None`, `period: str | None = None`, `condition: str | None = None`.
- **`ContradictionItem`**: `contradiction_id: NonBlank`, `collection_id: NonBlank`, `kind: Literal["numerical", "qualitative", "temporal", "condition"]`, `severity: Literal["high", "medium", "low"]`, `topic: NonBlank`, `explanation: NonBlank`, `side_a: ContradictionSide`, `side_b: ContradictionSide`.
- **`ContradictionReport`**: `collection_id: NonBlank`, `corpus_fingerprint: NonBlank`, `items: tuple[ContradictionItem, ...]`, `usage: TokenUsage | None = None`.
- **`QAResponse`**: `collection_id: NonBlank`, `question: NonBlank`, `status: Literal["answered", "insufficient_evidence"]`, `answer: str`, `citations: tuple[CitationRef, ...]`, `retrieved_evidence: tuple[RetrievedEvidence, ...]`, `coverage_warnings: tuple[str, ...]`, `usage: TokenUsage | None = None`.

### 7.2 Persistence Schemas Owned by Developer B

#### A. `IntelligenceStore` SQLite (`<processed_dir>/intelligence.sqlite3`)
Independent from `ledis.sqlite3`, initialized with WAL mode, `STRICT` tables, `_WRITER_LOCK`, and `BEGIN IMMEDIATE`:

- `fact_verifications(collection_id TEXT, fact_id TEXT, document_id TEXT, page_number INTEGER, status TEXT, method TEXT, rationale TEXT, page_hash TEXT, updated_at TEXT, PRIMARY KEY (collection_id, fact_id))`
- `llm_facts(collection_id TEXT, fact_id TEXT, document_id TEXT, page_number INTEGER, payload_json TEXT, page_hash TEXT, PRIMARY KEY (collection_id, fact_id))`
- `summaries(collection_id TEXT PRIMARY KEY, corpus_fingerprint TEXT, payload_json TEXT, updated_at TEXT)`
- `contradictions(collection_id TEXT PRIMARY KEY, corpus_fingerprint TEXT, payload_json TEXT, updated_at TEXT)`
- `api_usage_log(id INTEGER PRIMARY KEY AUTOINCREMENT, collection_id TEXT, operation TEXT, model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, estimated_cost_usd REAL, created_at TEXT)`

#### B. Retrieval Index Directory (`<index_dir>/<sha256(collection_id)>/`)
- `manifest.json`: `collection_id`, `embedding_model`, `dimension`, `unit_count`, `corpus_fingerprint`, `created_at`.
- `vector.faiss`: Serialized `faiss.IndexIDMap2(faiss.IndexFlatIP(dim))`.
- `bm25.pkl` (or JSON tokenized postings + `BM25Okapi` state; note: JSON token lists reconstructed into `BM25Okapi` at load time avoids `pickle` deserialization risks).
- `corpus_meta.jsonl`: Line-delimited `IndexableUnit` metadata (with `int64` FAISS row ID) matching vector & BM25 row positions.

---

## 8. Implementation Sequence

Implement and test one sprint at a time, running `python -m pytest` after every sprint:

1. **Sprint B1 — Contracts, Config, Store & LLM Client**:
   - Implement `intelligence/config.py`, `intelligence/schemas.py`, `intelligence/store.py`, `intelligence/llm.py`.
   - Unit tests with mocked `AsyncOpenAI` client (retries, 429 backoff, timeout, SecretStr redaction, budget cap, `IntelligenceStore` WAL/collection isolation).
2. **Sprint B2 — Embeddings, Vector Index, BM25 & Hybrid Retrieval**:
   - Implement `intelligence/embeddings.py`, `intelligence/vector_index.py`, `intelligence/keyword_index.py`, `intelligence/retrieval.py`.
   - Verify FAISS + BM25 + RRF, metadata filtering, `IndexableUnit` table support, `get_page()` hydration, index staleness detection, and multi-collection isolation.
3. **Sprint B3 — Contextual Fact Extraction & Evidence Verification**:
   - Implement `intelligence/fact_extraction.py` and `intelligence/verification.py`.
   - Verify substring grounding enforcement, deterministic vs. LLM verification overlay, and `iter_merged_facts()` preservation of original `raw_value` and `page_number`.
4. **Sprint B4 — Hierarchical Summarization, Contradiction Detection & Numerical Analytics**:
   - Implement `intelligence/summarization.py`, `intelligence/contradictions.py`, `intelligence/analytics.py`.
   - Verify bounded batching (simulated 1,000-page collection test), unit/condition/range safety in analytics, and contradiction precision on non-conflicting vs. conflicting facts.
5. **Sprint B5 — Intelligent Q&A & Evaluation Harness**:
   - Implement `intelligence/qa.py` and `intelligence/evaluation.py`.
   - Build synthetic ground-truth evaluation fixtures and measurable test assertions for all required metrics (Section 9).
6. **Sprint B6 — Streamlit Dashboard (`app.py` & `intelligence/dashboard/`)**:
   - Implement sidebar, all 6 tabs, `spawn`-safe upload/resume integration, and `streamlit.testing.v1.AppTest` regression tests.

---

## 9. Testing & Evaluation Strategy

All CI tests run offline using temporary directories, PyMuPDF fixtures, `SqliteCollectionReader`, and an injected fake `LLMClient` (deterministic embeddings + deterministic structured JSON responses). Live OpenAI tests are gated behind `@pytest.mark.live_openai` and skipped unless explicitly invoked with `OPENAI_API_KEY`.

### 9.1 Measurable Evaluation Metrics (`intelligence/evaluation.py`)

| Dimension | Metric(s) | Measurement Method & Ground Truth |
| --- | --- | --- |
| **Fact Extraction** | Precision, Recall, F1 | Exact match on `(page_number, normalized_value, unit, condition)` + fuzzy/exact `metric` & `entity` against extended `tests/fact_truth.json`-style fixtures (measuring deterministic-only vs. deterministic+LLM separately). |
| **Citation Accuracy** | Existence Rate, Grounding Rate | % of emitted `CitationRef`s where `reader.get_page(doc, page)` succeeds AND `quote` matches `page.text` (or table cell) verbatim/normalized. Target: 100% existence and verbatim quote match via deterministic post-check. |
| **Evidence Support Accuracy** | Verification Precision, Recall, False-Support Rate | Planted test suite of supported claims, subtly altered values/units/conditions (`5%` -> `6%`, `must not exceed` -> `at least`), and unsupported claims; measure `VerificationOutcome` classification accuracy. |
| **Contradiction Detection** | Precision, Recall | Benchmark corpus containing true numerical/condition/semantic contradictions paired with hard negatives (same metric across different `period`s, different `unit`s, or compatible bounds like `>= 25 MW` and `30 MW`). |
| **Numerical Extraction & Analytics** | Value/Unit Exactness, Aggregation Safety Rate | `Decimal` equality check on aggregated totals/deltas; assert 0 mixed-unit aggregations, 0 `rejected` facts included, and 0 unqualified aggregation of `condition` or range facts. |
| **Retrieval Relevance** | Recall@K (`K=5, 10`), MRR@10, NDCG@10 | Annotated `(query, relevant (document_id, page_number) pairs)` benchmark comparing Vector-only, BM25-only, and Hybrid RRF across lexical (exact invoice/figure) and semantic queries. |
| **Latency & Memory** | Indexing throughput (pages/s), Query latency (p50/p95 ms), Peak memory (`tracemalloc` KiB) | Timed runs over 1,000-page synthetic SQLite fixtures with mocked `LLMClient` (measuring CPU/FAISS/BM25/SQLite overhead independently of OpenAI network latency). |

*(No fabricated benchmark numbers are claimed prior to implementation and measurement.)*

---

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **Streamlit `ProcessPoolExecutor(spawn)` re-entry** | Streamlit reruns `app.py` on UI interaction; unguarded top-level extraction calls can recursively spawn worker pools or freeze | Keep `app.py` entrypoint minimal (`if __name__ == "__main__": main()`); place all UI and `process_documents`/`resume_collection` triggers inside guarded callbacks in `intelligence/dashboard/`; test with `AppTest` per `README.md`. |
| **Stale intelligence/indexes after `resume_collection()`** | Retried failed/partial pages change `pages`, `chunks`, and `facts` in `ledis.sqlite3`, invalidating FAISS/BM25/summaries/verifications | Compute deterministic `corpus_fingerprint` and per-page `page_hash`; check staleness on collection load and prompt/auto-rebuild affected collection artifacts. |
| **SQLite cross-DB drift (`ledis.sqlite3` vs `intelligence.sqlite3`)** | Deleting `ledis.sqlite3` without `processed_dir`/`index_dir` leaves orphan artifacts | Store `source_db_path` / `corpus_fingerprint` in `IntelligenceStore` & `manifest.json`; filter reads strictly against `reader.collection_id` and active `fact_id`/`chunk_id`s. |
| **OpenAI rate limits & runaway token cost on 1,000+ page PDFs** | `429 RateLimitError` failures or excessive API charges | Bounded `asyncio.Semaphore`, jittered `Retry-After` backoff, batched embeddings (`64`), multi-page map-reduce windows, pre-flight token/cost budget cap, and `IntelligenceStore` caching. |
| **LLM hallucinated citations or unverified numerical arithmetic** | Unfaithful summaries/Q&A or wrong totals | Mandatory deterministic substring/page existence check on every `CitationRef`; `Decimal`-only analytics excluding `rejected` facts and separating conditional/range facts; explicit `"insufficient_evidence"` refusal in Q&A. |
| **Corrupted `pickle` or non-atomic index writes** | Crashed index build leaves unreadable FAISS/BM25 files | Never use `pickle` for BM25 corpus (store JSON tokenized corpus and instantiate `BM25Okapi` cleanly); write all index files into temp dir and atomically `os.replace()`. |

---

## 11. Dependency Additions

Recommended additions to `requirements.txt` (aligned with `README.md` and `docs/HANDOVER.md`, deferred until Developer B implementation begins):

```text
# Developer B: AI intelligence, hybrid retrieval, analytics & Streamlit dashboard
openai>=1.60,<2
faiss-cpu>=1.9,<2
rank-bm25>=0.2.2,<0.3
numpy>=1.26,<3
pandas>=2.2,<3
plotly>=5.24,<6
streamlit>=1.42,<2
```

*Notes*:
- `openai` provides `AsyncOpenAI`, structured Pydantic parsing, and typed rate-limit/timeout exceptions (with `httpx` as transitive dependency).
- `faiss-cpu` requires `numpy` `float32` contiguous arrays.
- Avoiding `pickle` for BM25 and using `asyncio` stdlib primitives avoids adding `celery`, `redis`, `langchain`, or `langgraph`.

---

## 12. Dashboard Integration Plan (`app.py` & `intelligence/dashboard/`)

`app.py` serves as the thin Streamlit entry module (`st.set_page_config(...)`, initialization of `Config.from_env()` + `initialize_database()` + `IntelligenceStore`, and tab routing), delegating rendering and business logic to `intelligence/dashboard/` and `intelligence/`:

1. **Sidebar (`sidebar.py`)**:
   - **Collection Selector**: Populated by `list_collections(cfg)` showing `collection_id` and coverage quick-stats.
   - **Upload & Process PDFs**: `st.file_uploader(type=["pdf"], accept_multiple_files=True)` writes uploaded bytes to a temporary staging directory, invokes `core.pipeline.process_documents(..., collection_id=...)` with progress spinner, and cleans up temp staging files while `engines.ingestion` retains immutable snapshots in `upload_dir`.
   - **Recovery Controls**: If `coverage.pages_failed > 0` or `coverage.pages_pending > 0` or `summary.partial_pages > 0`, displays a prominent **Resume / Retry Failed & Partial Pages** button calling `resume_collection(...)` and flagging indexes for rebuild.
   - **Intelligence Pipeline Controls**: Single "Build / Refresh Indexes & AI Analysis" action (plus granular per-module triggers) gated cleanly when `OPENAI_API_KEY` and `LEDIS_OPENAI_MODEL` are configured (remaining usable for deterministic facts, BM25 search, coverage, and analytics even without an API key!).
2. **Tab 1 — Processing Status & Coverage (`overview_tab.py`)**:
   - KPI cards for `documents_total`, `documents_without_page_count`, `pages_total`, `full_pages`, `partial_pages`, `pages_failed`, `pages_pending`, and explicit disclaimer separating processing coverage from fact completeness.
   - Error table from `reader.iter_errors()` filterable by `stage` (`ingestion`, `document`, `worker`, `native`, `tables`, `ocr`, `fact_preservation`), `document_id`, and `page_number`.
3. **Tab 2 — Document Summaries (`summaries_tab.py`)**:
   - Displays Collection Executive Summary + expandable per-document summaries (`DocumentDisplayInfo.display_name`).
   - Coverage warning banner whenever failed/partial/pending pages exist.
   - Clickable `[doc, p.N]` citation buttons that populate `st.session_state["inspector_target"] = (document_id, page_number)` and open the Source Page Inspector.
4. **Tab 3 — Important Facts & Verification (`facts_tab.py`)**:
   - Interactive table combining deterministic + LLM facts (`iter_merged_facts`), filterable by `document_id`, `extraction_method`, `verification_status` (`verified`, `unverified`, `rejected`), `metric`, `unit`, and `period`.
   - Action buttons for deterministic verification and optional LLM verification, updating `IntelligenceStore` and refreshing badges.
5. **Tab 4 — Contradiction Reports (`contradictions_tab.py`)**:
   - Filterable list by `kind` and `severity`, rendering Side A vs. Side B cards with verbatim `evidence_text`, `raw_value`, `unit`, `period`, `condition`, and direct page citation links.
6. **Tab 5 — Numerical Analytics (`analytics_tab.py`)**:
   - Unit-grouped selector (never mixing currencies/units), toggle for `verified`-only vs. including `unverified` (clearly badged), separate tables for qualified/threshold facts (`condition != None`) and ranges (`..`), and `plotly` charts built from `Decimal`-accurate aggregations.
7. **Tab 6 — Evidence-Grounded Q&A & Source Page Inspector (`qa_tab.py`)**:
   - Left/top column: Query input, document/page metadata filters, retrieval mode selector (`hybrid` / `vector` / `bm25`), grounded answer with citation badges, and explicit `insufficient_evidence` banner when unanswerable.
   - Right/inspect panel: Calls `reader.get_page(document_id, page_number)` and `reader.iter_tables(document_id=...)` to render exact `PageRecord.text`, `extraction_method`, page status/errors, and structured `TableRecord.rows` for any selected citation.

---

## 13. Final Implementation Checklist

- [ ] **Ownership & Boundaries**: Zero edits to `core/`, `engines/`, `repository/`, `repository/schema.sql`, or shared `core/models.py`.
- [ ] **Configuration & Secrets**: `IntelligenceConfig` composes `core.config.Config`; `OPENAI_API_KEY` read only from `SecretStr` at client init, never logged, cached, or passed to worker pools.
- [ ] **Reader Discipline**: All `intelligence/` modules type-hint against `repository.contracts.CollectionReader` and stream large collections via iterators without full-corpus in-memory lists.
- [ ] **Citation Integrity**: Every summary claim, extracted fact, contradiction side, analytics point, and Q&A citation resolves to a valid `(collection_id, document_id, page_number)` via `reader.get_page()` with original 1-based page numbers.
- [ ] **Coverage & Failure Transparency**: Failed and partial pages are surfaced via `summarize_coverage()` and `iter_errors()`, never silently discarded.
- [ ] **Collection Isolation**: Separate index subdirectories (`index_dir/<sha256(collection_id)>/`) and strict `collection_id` keys in `IntelligenceStore`.
- [ ] **Bounded OpenAI Calls**: Async semaphore concurrency (`openai_max_concurrency`), request timeouts (`openai_timeout_seconds`), jittered rate-limit backoff, batched embeddings, bounded map-reduce summarization windows, and token/cost budget checks.
- [ ] **Numerical & Verification Safety**: Deterministic facts remain `unverified` until verified; `rejected` facts excluded from analytics/evidence; units never implicitly converted; `condition` and range facts separated from exact scalars; `Decimal` used for aggregations.
- [ ] **Dependencies & Testing**: `requirements.txt` updated cleanly; full offline unit/integration/evaluation test suite passes under `python -m pytest` (with mocked `LLMClient` + `AppTest`); Developer A's existing 220+ tests remain green.
