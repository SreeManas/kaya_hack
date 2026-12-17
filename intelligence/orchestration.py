"""Unified end-to-end orchestration layer connecting ingestion, indexing, intelligence, and Q&A."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Iterable, Sequence
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from core.config import Config
from core.models import Contract, Count, NonBlank, PipelineResult, ProcessingError
from intelligence.bm25_index import (
    BM25CollectionIndex,
    BM25IndexError,
    build_or_load_bm25_index,
    collection_bm25_index_dir,
)
from intelligence.config import IntelligenceConfig
from intelligence.contradictions import ContradictionDetectionError, detect_contradictions
from intelligence.embeddings import EmbeddingProvider, OpenAIEmbeddingService
from intelligence.hybrid_retrieval import HybridRetriever, RetrievalMode
from intelligence.llm_client import OpenAIClient, OpenAIConfigurationError
from intelligence.numerical_analytics import analyze_numerical_facts
from intelligence.qa import QuestionAnsweringError, answer_question
from intelligence.schemas import (
    CollectionSummary,
    CollectionSummaryReport,
    ContradictionReport,
    NumericalAnalyticsReport,
    QAResponse,
    RetrievalFilter,
)
from intelligence.store import IntelligenceStore, list_collections as store_list_collections
from intelligence.summarization import SummarizationError, summarize_collection
from intelligence.vector_index import (
    VectorCollectionIndex,
    VectorIndexError,
    build_or_load_vector_index,
    collection_vector_index_dir,
    compute_corpus_fingerprint,
)
from intelligence.verification import (
    VerificationBatchResult,
    extract_and_verify_facts,
    verify_collection_facts,
)
from repository.sqlite import SqliteCollectionReader

logger = logging.getLogger(__name__)

StageStatus = Literal["pending", "running", "completed", "partial", "failed", "skipped"]

_STAGE_LOCKS_GUARD = threading.Lock()
_STAGE_LOCKS: dict[tuple[Path, str], threading.Lock] = {}


def _get_collection_stage_lock(processed_dir: Path, collection_id: str) -> threading.Lock:
    key = (processed_dir.resolve(), collection_id)
    with _STAGE_LOCKS_GUARD:
        lock = _STAGE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STAGE_LOCKS[key] = lock
        return lock


def _stat_token(path: Path) -> tuple[bool, int, int]:
    try:
        st = path.stat()
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


def _wal_token(path: Path) -> tuple[bool, int, int]:
    """Ignore zero-byte WAL files created transiently by read-only SQLite opens."""
    try:
        st = path.stat()
        if st.st_size == 0:
            return (False, 0, 0)
        return (True, st.st_mtime_ns, st.st_size)
    except OSError:
        return (False, 0, 0)


async def _close_resources_safely(
    *,
    sync_resources: Sequence[Any] = (),
    async_resources: Sequence[Any] = (),
    secret: str = "",
) -> None:
    """Best-effort independent cleanup for owned resources; never masks caller exceptions."""
    for res in sync_resources:
        if res is None:
            continue
        close_fn = getattr(res, "close", None)
        if close_fn is None:
            continue
        try:
            close_fn()
        except Exception as exc:
            logger.warning("Failed to close resource: %s", _redact_msg(f"{type(exc).__name__}: {exc}", secret))

    for res in async_resources:
        if res is None:
            continue
        aclose_fn = getattr(res, "aclose", None)
        if aclose_fn is None:
            continue
        try:
            await aclose_fn()
        except Exception as exc:
            logger.warning("Failed to async-close resource: %s", _redact_msg(f"{type(exc).__name__}: {exc}", secret))

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]+|Bearer\s+\S+|api[_-]?key\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _redact_msg(text: str, secret: str = "") -> str:
    cleaned = text.replace(secret, "[REDACTED]") if secret else text
    cleaned = _SECRET_RE.sub("[REDACTED]", cleaned)
    collapsed = " ".join(cleaned.split())
    return collapsed[:320] + "..." if len(collapsed) > 320 else collapsed


class StageState(Contract):
    """Execution status for one named pipeline stage on a collection."""

    stage: NonBlank
    status: StageStatus
    message: str = ""
    updated_at: NonBlank
    error_count: Count = 0


class CollectionRunState(Contract):
    """Persisted stage-status snapshot for one collection under processed_dir."""

    collection_id: NonBlank
    updated_at: NonBlank
    stages: dict[str, StageState] = {}
    last_warnings: tuple[str, ...] = ()


class IndexHealthStatus(Contract):
    """Current BM25 and FAISS index availability and staleness summary."""

    collection_id: NonBlank
    corpus_fingerprint: NonBlank
    bm25_available: bool
    bm25_units: Count = 0
    bm25_stale: bool = False
    vector_available: bool = False
    vector_units: Count = 0
    vector_stale: bool = False
    warnings: tuple[str, ...] = ()


class CollectionOverviewStats(Contract):
    """Actual persisted statistics for a collection (no fabricated demo metrics)."""

    collection_id: NonBlank
    documents_total: Count
    pages_processed: Count
    pages_failed: Count
    facts_total: Count
    facts_verified: Count
    facts_unverified: Count
    facts_rejected: Count
    chunks_total: Count
    index_health: IndexHealthStatus
    contradictions_count: int | None = None
    has_summary: bool = False
    has_numerical_analytics: bool = False
    run_state: CollectionRunState | None = None


class StartupDiagnostics(Contract):
    """Startup dependency and configuration readiness check (never exposes secrets)."""

    python_version: str
    pymupdf_installed: bool
    pdfplumber_installed: bool
    pytesseract_installed: bool
    tesseract_binary_available: bool
    openai_sdk_installed: bool
    faiss_installed: bool
    streamlit_installed: bool
    openai_api_key_configured: bool
    openai_model_configured: str | None = None
    issues: tuple[str, ...] = ()


class PipelineExecutionReport(Contract):
    """Combined outcome of orchestrating intelligence stages on a processed collection."""

    collection_id: NonBlank
    pipeline_result: PipelineResult | None = None
    verification_result: VerificationBatchResult | None = None
    contextual_facts_added: Count = 0
    bm25_unit_count: Count = 0
    vector_unit_count: Count = 0
    summary_report: CollectionSummaryReport | None = None
    contradiction_report: ContradictionReport | None = None
    numerical_report: NumericalAnalyticsReport | None = None
    run_state: CollectionRunState
    warnings: tuple[str, ...] = ()


class LEDISOrchestrator:
    """Coherent application coordinator connecting foundation ingestion with Developer B intelligence."""

    def __init__(
        self,
        config: IntelligenceConfig | None = None,
        *,
        store: IntelligenceStore | None = None,
        llm_client: OpenAIClient | Any | None = None,
        embedding_service: EmbeddingProvider | None = None,
    ) -> None:
        self._config = config or IntelligenceConfig.from_env()
        if store is not None and store.config.core.processed_dir != self._config.core.processed_dir:
            raise ValueError("store and config must share the same processed_dir")
        self._store = store or IntelligenceStore(self._config)
        self._injected_llm = llm_client
        self._injected_embedder = embedding_service
        self._health_lock = threading.Lock()
        self._health_cache: dict[str, tuple[tuple[Any, ...], IndexHealthStatus]] = {}

    @property
    def config(self) -> IntelligenceConfig:
        return self._config

    @property
    def store(self) -> IntelligenceStore:
        return self._store

    def _secret_value(self) -> str:
        if self._config.core.openai_api_key is None:
            return ""
        return self._config.core.openai_api_key.get_secret_value()

    def has_llm_credentials(self) -> bool:
        if self._injected_llm is not None:
            return True
        sec = self._secret_value()
        return bool(sec.strip()) and bool(
            self._config.core.openai_model and self._config.core.openai_model.strip()
        )

    def has_embedding_credentials(self) -> bool:
        if self._injected_embedder is not None:
            return True
        sec = self._secret_value()
        return bool(sec.strip())

    def startup_diagnostics(self) -> StartupDiagnostics:
        """Inspect runtime dependencies and non-secret configuration readiness."""
        import sys

        pymupdf_ok = importlib.util.find_spec("fitz") is not None or importlib.util.find_spec("pymupdf") is not None
        pdfplumber_ok = importlib.util.find_spec("pdfplumber") is not None
        pytesseract_ok = importlib.util.find_spec("pytesseract") is not None
        tess_cmd = self._config.core.tesseract_cmd
        tess_bin = shutil.which(tess_cmd) is not None or Path(tess_cmd).is_file()
        openai_ok = importlib.util.find_spec("openai") is not None
        faiss_ok = importlib.util.find_spec("faiss") is not None
        st_ok = importlib.util.find_spec("streamlit") is not None
        key_ok = bool(self._secret_value().strip())
        model = self._config.core.openai_model

        issues: list[str] = []
        if not pymupdf_ok or not pdfplumber_ok:
            issues.append(
                "PDF extraction libraries (PyMuPDF / pdfplumber) are not installed; PDF upload/processing requires them."
            )
        if self._config.core.ocr_enabled and not tess_bin:
            issues.append(
                f"Tesseract executable ({tess_cmd!r}) not found; scanned-PDF OCR fallback will be unavailable."
            )
        if not key_ok:
            issues.append(
                "OPENAI_API_KEY is not set; contextual LLM extraction, embeddings/vector search, summarization, and live Q&A will be unavailable (deterministic verification, BM25 search, contradiction checks, numerical analytics, and offline evaluation remain available)."
            )
        elif not model or not model.strip():
            issues.append(
                "LEDIS_OPENAI_MODEL is not configured; LLM calls require either LEDIS_OPENAI_MODEL or an explicit model override."
            )

        return StartupDiagnostics(
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            pymupdf_installed=pymupdf_ok,
            pdfplumber_installed=pdfplumber_ok,
            pytesseract_installed=pytesseract_ok,
            tesseract_binary_available=tess_bin,
            openai_sdk_installed=openai_ok,
            faiss_installed=faiss_ok,
            streamlit_installed=st_ok,
            openai_api_key_configured=key_ok,
            openai_model_configured=model,
            issues=tuple(issues),
        )

    def _stage_state_path(self, collection_id: str) -> Path:
        digest = hashlib.sha256(collection_id.encode("utf-8")).hexdigest()
        return self._config.core.processed_dir / "stage_status" / f"{digest}.json"

    def _legacy_stage_state_path(self, collection_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", collection_id)
        return self._config.core.processed_dir / "stage_status" / f"{safe}.json"

    def _read_run_state_unlocked(self, collection_id: str) -> CollectionRunState | None:
        primary = self._stage_state_path(collection_id)
        for candidate in (primary, self._legacy_stage_state_path(collection_id)):
            if not candidate.is_file():
                continue
            try:
                loaded = CollectionRunState.model_validate_json(candidate.read_text(encoding="utf-8"))
            except Exception:
                continue
            if loaded.collection_id == collection_id:
                return loaded
        return None

    def get_run_state(self, collection_id: str) -> CollectionRunState | None:
        lock = _get_collection_stage_lock(self._config.core.processed_dir, collection_id)
        with lock:
            return self._read_run_state_unlocked(collection_id)

    def _save_run_state_unlocked(self, state: CollectionRunState) -> None:
        path = self._stage_state_path(state.collection_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = state.model_dump_json(indent=2)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _save_run_state(self, state: CollectionRunState) -> None:
        lock = _get_collection_stage_lock(self._config.core.processed_dir, state.collection_id)
        with lock:
            self._save_run_state_unlocked(state)

    def _update_stage(
        self,
        collection_id: str,
        stage: str,
        status: StageStatus,
        message: str = "",
        *,
        error_count: int = 0,
        warnings: Sequence[str] = (),
    ) -> CollectionRunState:
        lock = _get_collection_stage_lock(self._config.core.processed_dir, collection_id)
        with lock:
            existing = self._read_run_state_unlocked(collection_id)
            stages = dict(existing.stages) if existing is not None else {}
            now = _now_iso()
            stages[stage] = StageState(
                stage=stage,
                status=status,
                message=_redact_msg(message, self._secret_value()),
                updated_at=now,
                error_count=error_count,
            )
            merged_warnings = tuple(
                dict.fromkeys(
                    list(existing.last_warnings if existing is not None else ())
                    + [_redact_msg(w, self._secret_value()) for w in warnings if w.strip()]
                )
            )[-25:]
            state = CollectionRunState(
                collection_id=collection_id,
                updated_at=now,
                stages=stages,
                last_warnings=merged_warnings,
            )
            self._save_run_state_unlocked(state)
            return state

    def list_collections(self) -> tuple[CollectionSummary, ...]:
        return store_list_collections(self._config)

    def reader(self, collection_id: str) -> SqliteCollectionReader:
        return SqliteCollectionReader(collection_id, config=self._config.core)

    def _health_cache_token(self, collection_id: str) -> tuple[Any, ...]:
        db_path = self._config.core.database_path
        db_stat = _stat_token(db_path)
        wal_stat = _wal_token(db_path.with_name(db_path.name + "-wal"))
        chunk_sig: tuple[int, int, int] = (0, 0, 0)
        if db_path.is_file():
            try:
                uri = f"file:{db_path.as_posix()}?mode=ro"
                with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
                    row = conn.execute(
                        "SELECT COUNT(*), COALESCE(MAX(rowid), 0), COALESCE(SUM(LENGTH(text)), 0) FROM chunks WHERE collection_id = ?",
                        (collection_id,),
                    ).fetchone()
                    if row is not None:
                        chunk_sig = (int(row[0]), int(row[1]), int(row[2]))
            except sqlite3.Error:
                chunk_sig = (-1, -1, -1)

        bm25_dir = collection_bm25_index_dir(self._config, collection_id)
        bm25_db = bm25_dir / "bm25.sqlite3"
        bm25_sig = (_stat_token(bm25_db), _wal_token(bm25_dir / "bm25.sqlite3-wal"))

        vec_dir = collection_vector_index_dir(self._config, collection_id)
        active_json_path = vec_dir / "active.json"
        active_bytes: bytes | None = None
        if active_json_path.is_file():
            try:
                active_bytes = active_json_path.read_bytes()
            except OSError:
                active_bytes = None
        vec_sig = (
            active_bytes,
            _stat_token(vec_dir / "index.faiss"),
            _stat_token(vec_dir / "metadata.json"),
        )
        return (db_stat, wal_stat, chunk_sig, bm25_sig, vec_sig)

    def _compute_index_health(self, collection_id: str) -> IndexHealthStatus:
        reader = self.reader(collection_id)
        fp = compute_corpus_fingerprint(reader)
        warnings: list[str] = []

        bm25_ok = False
        bm25_units = 0
        bm25_stale = False
        try:
            bm25 = BM25CollectionIndex.load(self._config, collection_id)
            try:
                bm25_ok = True
                bm25_units = bm25.unit_count
                bm25_stale = bm25.corpus_fingerprint != fp
                if bm25_stale:
                    warnings.append("BM25 keyword index is stale relative to repository corpus.")
            finally:
                bm25.close()
        except Exception:
            bm25_ok = False

        vec_ok = False
        vec_units = 0
        vec_stale = False
        try:
            vec = VectorCollectionIndex.load(self._config, collection_id)
            try:
                vec_ok = True
                vec_units = vec.unit_count
                vec_stale = vec.corpus_fingerprint != fp
                if vec_stale:
                    warnings.append("FAISS vector index is stale relative to repository corpus.")
            finally:
                vec.close()
        except Exception:
            vec_ok = False

        return IndexHealthStatus(
            collection_id=collection_id,
            corpus_fingerprint=fp,
            bm25_available=bm25_ok,
            bm25_units=bm25_units,
            bm25_stale=bm25_stale,
            vector_available=vec_ok,
            vector_units=vec_units,
            vector_stale=vec_stale,
            warnings=tuple(warnings),
        )

    def check_index_health(self, collection_id: str, *, use_cache: bool = True) -> IndexHealthStatus:
        if use_cache:
            pre_token = self._health_cache_token(collection_id)
            with self._health_lock:
                cached = self._health_cache.get(collection_id)
                if cached is not None and cached[0] == pre_token:
                    return cached[1]

        last_status: IndexHealthStatus | None = None
        for _attempt in range(2):
            before_token = self._health_cache_token(collection_id)
            status = self._compute_index_health(collection_id)
            after_token = self._health_cache_token(collection_id)
            last_status = status

            if before_token == after_token:
                if use_cache:
                    with self._health_lock:
                        self._health_cache[collection_id] = (before_token, status)
                return status

        assert last_status is not None
        conservative_warnings = tuple(
            dict.fromkeys(
                list(last_status.warnings)
                + [
                    "Concurrent corpus or index changes occurred during index health validation; result is conservative and uncached."
                ]
            )
        )
        return IndexHealthStatus(
            collection_id=last_status.collection_id,
            corpus_fingerprint=last_status.corpus_fingerprint,
            bm25_available=last_status.bm25_available,
            bm25_units=last_status.bm25_units,
            bm25_stale=True if last_status.bm25_available else False,
            vector_available=last_status.vector_available,
            vector_units=last_status.vector_units,
            vector_stale=True if last_status.vector_available else False,
            warnings=conservative_warnings,
        )

    def get_collection_overview(self, collection_id: str) -> CollectionOverviewStats:
        reader = self.reader(collection_id)
        cov = reader.get_coverage()

        facts_total = 0
        facts_verified = 0
        facts_unverified = 0
        facts_rejected = 0
        for fact in self._store.iter_merged_facts(reader, include_rejected=True):
            facts_total += 1
            if fact.verification_status == "verified":
                facts_verified += 1
            elif fact.verification_status == "rejected":
                facts_rejected += 1
            else:
                facts_unverified += 1

        chunks_total = sum(1 for _ in reader.iter_chunks())
        index_health = self.check_index_health(collection_id)
        con_rep = self._store.get_contradictions(collection_id)
        sum_rep = self._store.get_summary(collection_id)
        num_path = self._config.core.processed_dir / "numerical_analytics" / f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', collection_id)}_all.json"

        return CollectionOverviewStats(
            collection_id=collection_id,
            documents_total=cov.documents_total,
            pages_processed=cov.pages_processed,
            pages_failed=cov.pages_failed,
            facts_total=facts_total,
            facts_verified=facts_verified,
            facts_unverified=facts_unverified,
            facts_rejected=facts_rejected,
            chunks_total=chunks_total,
            index_health=index_health,
            contradictions_count=len(con_rep.items) if con_rep is not None else None,
            has_summary=sum_rep is not None,
            has_numerical_analytics=num_path.is_file(),
            run_state=self.get_run_state(collection_id),
        )

    def ingest_and_process(
        self,
        file_paths: Iterable[str | Path],
        *,
        collection_id: str | None = None,
    ) -> PipelineResult:
        """Ingest PDFs and execute deterministic extraction via Developer A's core.pipeline."""
        try:
            from core.pipeline import process_documents
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"PDF processing dependencies are unavailable ({exc.name}); install PyMuPDF and pdfplumber."
            ) from exc

        res = process_documents(file_paths, collection_id=collection_id, config=self._config.core)
        status: StageStatus = "partial" if (res.coverage.pages_failed > 0 or res.error_count > 0) else "completed"
        if res.coverage.pages_total > 0 and res.coverage.pages_processed == 0 and res.coverage.pages_failed > 0:
            status = "failed"
        self._update_stage(
            res.collection_id,
            "ingestion",
            status,
            f"Processed {res.coverage.pages_processed}/{res.coverage.pages_total} pages ({res.coverage.pages_failed} failed).",
            error_count=res.error_count,
        )
        return res

    def resume_processing(
        self,
        collection_id: str,
        *,
        retry_failed: bool = True,
        retry_partial: bool = False,
    ) -> PipelineResult:
        """Resume incomplete/failed PDF extraction via Developer A's core.pipeline."""
        try:
            from core.pipeline import resume_collection
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                f"PDF processing dependencies are unavailable ({exc.name}); install PyMuPDF and pdfplumber."
            ) from exc

        self._update_stage(collection_id, "ingestion", "running", "Resuming collection extraction...")
        res = resume_collection(
            collection_id,
            retry_failed=retry_failed,
            retry_partial=retry_partial,
            config=self._config.core,
        )
        status: StageStatus = "partial" if (res.coverage.pages_failed > 0 or res.error_count > 0) else "completed"
        if res.coverage.pages_total > 0 and res.coverage.pages_processed == 0 and res.coverage.pages_failed > 0:
            status = "failed"
        self._update_stage(
            collection_id,
            "ingestion",
            status,
            f"Resumed: {res.coverage.pages_processed}/{res.coverage.pages_total} pages processed ({res.coverage.pages_failed} failed).",
            error_count=res.error_count,
        )
        return res

    async def run_intelligence_pipeline(
        self,
        collection_id: str,
        *,
        enable_llm: bool = True,
        force_rebuild: bool = False,
        include_unverified_analytics: bool = True,
    ) -> PipelineExecutionReport:
        """Execute intelligence stages (B2-B4) on an ingested collection with stage isolation."""
        reader = self.reader(collection_id)
        warnings: list[str] = []
        verification_res: VerificationBatchResult | None = None
        contextual_added = 0
        bm25_units = 0
        vector_units = 0
        summary_rep: CollectionSummaryReport | None = None
        contradiction_rep: ContradictionReport | None = None
        numerical_rep: NumericalAnalyticsReport | None = None

        cov = reader.get_coverage()
        if cov.pages_failed > 0:
            warnings.append(
                f"Collection has {cov.pages_failed} failed page(s); intelligence covers processed pages only."
            )

        # Acquire optional LLM/embedding clients lazily inside try/finally so partial init cleans up cleanly.
        owned_llm: OpenAIClient | None = None
        owned_embedder: OpenAIEmbeddingService | None = None
        active_llm: Any | None = self._injected_llm
        active_embedder: EmbeddingProvider | None = self._injected_embedder

        try:
            if cov.pages_processed == 0:
                skip_msg = "Skipped: collection has 0 processed pages."
                warnings.append(skip_msg)
                for st_name in (
                    "fact_extraction_and_verification",
                    "bm25_index",
                    "vector_index",
                    "summarization",
                    "contradictions",
                    "numerical_analytics",
                ):
                    self._update_stage(collection_id, st_name, "skipped", skip_msg)
                run_state = self.get_run_state(collection_id) or CollectionRunState(
                    collection_id=collection_id, updated_at=_now_iso()
                )
                return PipelineExecutionReport(
                    collection_id=collection_id,
                    pipeline_result=None,
                    verification_result=None,
                    contextual_facts_added=0,
                    bm25_unit_count=0,
                    vector_unit_count=0,
                    summary_report=None,
                    contradiction_report=None,
                    numerical_report=None,
                    run_state=run_state,
                    warnings=tuple(dict.fromkeys(warnings)),
                )

            if enable_llm and active_llm is None and self.has_llm_credentials():
                owned_llm = OpenAIClient(self._config, store=self._store)
                active_llm = owned_llm
            if active_embedder is None and self.has_embedding_credentials():
                try:
                    owned_embedder = OpenAIEmbeddingService(self._config, store=self._store)
                    active_embedder = owned_embedder
                except OpenAIConfigurationError as exc:
                    warnings.append(f"Embedding service skipped: {_redact_msg(str(exc), self._secret_value())}")

            # Stage A: B3 Contextual Extraction (if LLM) & Deterministic Verification (always)
            if enable_llm and active_llm is not None:
                self._update_stage(collection_id, "fact_extraction_and_verification", "running")
                try:
                    ctx_res, verification_res = await extract_and_verify_facts(
                        reader,
                        active_llm,
                        self._store,
                        self._config,
                        force_rebuild=force_rebuild,
                        force_reverify=force_rebuild,
                    )
                    contextual_added = len(ctx_res.facts)
                    warnings.extend(ctx_res.warnings)
                    self._update_stage(
                        collection_id,
                        "fact_extraction_and_verification",
                        "completed",
                        f"Extracted {contextual_added} contextual facts; verified {verification_res.verified_count}, unverified {verification_res.unverified_count}, rejected {verification_res.rejected_count}.",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                    warnings.append(f"Contextual LLM extraction failed ({msg}); running deterministic verification.")
                    try:
                        verification_res = verify_collection_facts(
                            reader, self._store, self._config, force_reverify=force_rebuild
                        )
                        self._update_stage(
                            collection_id,
                            "fact_extraction_and_verification",
                            "partial",
                            f"Contextual extraction failed; deterministic verification processed {verification_res.verified_count} verified facts.",
                            error_count=1,
                        )
                    except Exception as ver_exc:
                        ver_msg = _redact_msg(f"{type(ver_exc).__name__}: {ver_exc}", self._secret_value())
                        warnings.append(
                            f"Fallback deterministic verification also failed ({ver_msg}); continuing independent stages."
                        )
                        self._update_stage(
                            collection_id,
                            "fact_extraction_and_verification",
                            "failed",
                            f"Contextual extraction failed ({msg}); deterministic verification fallback failed ({ver_msg}).",
                            error_count=2,
                        )
            else:
                self._update_stage(collection_id, "fact_extraction_and_verification", "running")
                try:
                    verification_res = verify_collection_facts(
                        reader, self._store, self._config, force_reverify=force_rebuild
                    )
                    msg = (
                        f"Deterministic verification only (LLM skipped): {verification_res.verified_count} verified, "
                        f"{verification_res.unverified_count} unverified, {verification_res.rejected_count} rejected."
                    )
                    self._update_stage(collection_id, "fact_extraction_and_verification", "completed", msg)
                except Exception as ver_exc:
                    ver_msg = _redact_msg(f"{type(ver_exc).__name__}: {ver_exc}", self._secret_value())
                    warnings.append(f"Deterministic verification failed: {ver_msg}")
                    self._update_stage(
                        collection_id,
                        "fact_extraction_and_verification",
                        "failed",
                        ver_msg,
                        error_count=1,
                    )

            # Stage B1: BM25 Keyword Index (always local, no API key)
            self._update_stage(collection_id, "bm25_index", "running")
            try:
                bm25 = build_or_load_bm25_index(reader, self._config, force_rebuild=force_rebuild)
                try:
                    bm25_units = bm25.unit_count
                finally:
                    bm25.close()
                self._update_stage(collection_id, "bm25_index", "completed", f"Indexed {bm25_units} chunk(s).")
            except Exception as exc:
                msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                warnings.append(f"BM25 indexing failed: {msg}")
                self._update_stage(collection_id, "bm25_index", "failed", msg, error_count=1)

            # Stage B2: FAISS Vector Index (requires embedding provider)
            if active_embedder is not None:
                self._update_stage(collection_id, "vector_index", "running")
                try:
                    vidx = await build_or_load_vector_index(
                        reader, active_embedder, self._config, force_rebuild=force_rebuild
                    )
                    try:
                        vector_units = vidx.unit_count
                    finally:
                        vidx.close()
                    self._update_stage(collection_id, "vector_index", "completed", f"Indexed {vector_units} vector(s).")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                    warnings.append(f"Vector indexing failed: {msg}")
                    self._update_stage(collection_id, "vector_index", "failed", msg, error_count=1)
            else:
                self._update_stage(
                    collection_id,
                    "vector_index",
                    "skipped",
                    "Skipped: no OpenAI embedding key or embedding service configured.",
                )

            # Stage C: Hierarchical Summarization (requires LLM)
            if enable_llm and active_llm is not None:
                self._update_stage(collection_id, "summarization", "running")
                try:
                    summary_rep = await summarize_collection(
                        reader, active_llm, self._store, self._config, force_rebuild=force_rebuild
                    )
                    warnings.extend(summary_rep.warnings)
                    self._update_stage(
                        collection_id,
                        "summarization",
                        "completed",
                        f"Generated {len(summary_rep.executive_claims)} executive claims across {len(summary_rep.documents)} document(s).",
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                    warnings.append(f"Summarization failed: {msg}")
                    self._update_stage(collection_id, "summarization", "failed", msg, error_count=1)
            else:
                self._update_stage(
                    collection_id,
                    "summarization",
                    "skipped",
                    "Skipped: LLM disabled or OpenAI credentials/model missing.",
                )

            # Stage D: Contradiction Detection (works deterministically even when llm=None)
            self._update_stage(collection_id, "contradictions", "running")
            try:
                contradiction_rep = await detect_contradictions(
                    reader,
                    self._store,
                    self._config,
                    llm=active_llm if enable_llm else None,
                    force_rebuild=force_rebuild,
                    skip_failed_llm_batches=True,
                )
                warnings.extend(contradiction_rep.warnings)
                self._update_stage(
                    collection_id,
                    "contradictions",
                    "completed",
                    f"Detected {len(contradiction_rep.items)} potential contradiction(s).",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                warnings.append(f"Contradiction detection failed: {msg}")
                self._update_stage(collection_id, "contradictions", "failed", msg, error_count=1)

            # Stage E: Numerical Analytics (deterministic)
            self._update_stage(collection_id, "numerical_analytics", "running")
            try:
                numerical_rep = analyze_numerical_facts(
                    reader,
                    self._store,
                    self._config,
                    include_unverified=include_unverified_analytics,
                    force_rebuild=force_rebuild,
                )
                warnings.extend(numerical_rep.warnings)
                self._update_stage(
                    collection_id,
                    "numerical_analytics",
                    "completed",
                    f"Analyzed {numerical_rep.coverage.facts_considered} numerical facts into {numerical_rep.coverage.comparable_groups} comparable group(s).",
                )
            except Exception as exc:
                msg = _redact_msg(f"{type(exc).__name__}: {exc}", self._secret_value())
                warnings.append(f"Numerical analytics failed: {msg}")
                self._update_stage(collection_id, "numerical_analytics", "failed", msg, error_count=1)

            run_state = self.get_run_state(collection_id) or CollectionRunState(
                collection_id=collection_id, updated_at=_now_iso()
            )
            return PipelineExecutionReport(
                collection_id=collection_id,
                pipeline_result=None,
                verification_result=verification_res,
                contextual_facts_added=contextual_added,
                bm25_unit_count=bm25_units,
                vector_unit_count=vector_units,
                summary_report=summary_rep,
                contradiction_report=contradiction_rep,
                numerical_report=numerical_rep,
                run_state=run_state,
                warnings=tuple(dict.fromkeys(warnings)),
            )
        finally:
            await _close_resources_safely(
                async_resources=(owned_llm, owned_embedder),
                secret=self._secret_value(),
            )

    async def ask_question(
        self,
        collection_id: str,
        question: str,
        *,
        top_k: int | None = None,
        filters: RetrievalFilter | None = None,
        mode: RetrievalMode = "hybrid",
        require_verified: bool = False,
        allow_degraded: bool = True,
        check_staleness: bool = True,
    ) -> QAResponse:
        """Answer a collection question using loaded compatible indexes, HybridRetriever, and Q&A validation."""
        reader = self.reader(collection_id)
        cov = reader.get_coverage()
        if cov.documents_total == 0 or cov.pages_processed == 0:
            return QAResponse(
                collection_id=collection_id,
                question=question.strip(),
                status="insufficient_evidence",
                answer="Insufficient evidence to answer the question because the collection has no processed documents or pages.",
                citations=(),
                retrieved_evidence=(),
                coverage_warnings=("Collection contains no processed pages.",),
                usage=None,
            )

        bm25: BM25CollectionIndex | None = None
        vidx: VectorCollectionIndex | None = None
        owned_llm: OpenAIClient | None = None
        owned_embedder: OpenAIEmbeddingService | None = None
        active_llm: Any | None = self._injected_llm
        active_embedder: EmbeddingProvider | None = self._injected_embedder

        effective_mode = mode
        extra_warnings: list[str] = []

        try:
            if active_llm is None:
                if not self.has_llm_credentials():
                    raise OpenAIConfigurationError(
                        "OpenAI API key and model are required for Q&A synthesis."
                    )
                owned_llm = OpenAIClient(self._config, store=self._store)
                active_llm = owned_llm

            if active_embedder is None and mode in ("hybrid", "vector") and self.has_embedding_credentials():
                owned_embedder = OpenAIEmbeddingService(self._config, store=self._store)
                active_embedder = owned_embedder

            if effective_mode in ("hybrid", "bm25"):
                try:
                    bm25 = BM25CollectionIndex.load(self._config, collection_id)
                except BM25IndexError as exc:
                    if effective_mode == "bm25" or not allow_degraded:
                        raise QuestionAnsweringError(f"BM25 index unavailable: {exc}") from exc
                    extra_warnings.append(f"BM25 index unavailable ({exc}); attempting vector-only retrieval.")
                    bm25 = None

            if effective_mode in ("hybrid", "vector"):
                if active_embedder is None:
                    if effective_mode == "vector" or not allow_degraded or bm25 is None:
                        raise OpenAIConfigurationError(
                            "Embedding service/API key is required for vector retrieval."
                        )
                    effective_mode = "bm25"
                    extra_warnings.append(
                        "Vector embedding service unavailable; falling back to BM25 keyword retrieval."
                    )
                else:
                    try:
                        vidx = VectorCollectionIndex.load(
                            self._config,
                            collection_id,
                            expected_embedding_model=active_embedder.model_name,
                            expected_dimension=active_embedder.expected_dimension,
                        )
                    except VectorIndexError as exc:
                        if effective_mode == "vector" or not allow_degraded or bm25 is None:
                            raise QuestionAnsweringError(f"Vector index unavailable: {exc}") from exc
                        effective_mode = "bm25"
                        extra_warnings.append(
                            f"Vector index unavailable ({exc}); falling back to BM25 keyword retrieval."
                        )

            retriever = HybridRetriever(
                self._config,
                embedding_service=active_embedder,
                vector_index=vidx,
                bm25_index=bm25,
            )
            resp = await answer_question(
                reader,
                retriever,
                active_llm,
                question,
                self._config,
                store=self._store,
                top_k=top_k,
                filters=filters,
                mode=effective_mode,
                allow_degraded=allow_degraded,
                check_staleness=check_staleness,
                require_verified=require_verified,
            )
            if extra_warnings:
                resp = resp.model_copy(
                    update={
                        "coverage_warnings": tuple(
                            dict.fromkeys(list(extra_warnings) + list(resp.coverage_warnings))
                        )
                    }
                )
            return resp
        finally:
            await _close_resources_safely(
                sync_resources=(vidx, bm25),
                async_resources=(owned_llm, owned_embedder),
                secret=self._secret_value(),
            )

    def get_numerical_analytics(
        self,
        collection_id: str,
        *,
        document_id: str | None = None,
        include_unverified: bool = True,
        force_rebuild: bool = False,
    ) -> NumericalAnalyticsReport:
        reader = self.reader(collection_id)
        return analyze_numerical_facts(
            reader,
            self._store,
            self._config,
            document_id=document_id,
            include_unverified=include_unverified,
            force_rebuild=force_rebuild,
        )
