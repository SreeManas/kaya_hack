"""Independent SQLite persistence for Developer B intelligence artifacts."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

from pydantic import Field

from core.config import Config
from core.exceptions import DatabaseInitializationError
from core.models import Contract, Count, FactRecord, NonBlank
from intelligence.config import IntelligenceConfig
from intelligence.schemas import (
    CollectionSummary,
    CollectionSummaryReport,
    ContradictionReport,
    TokenUsage,
    VerificationOutcome,
)
from repository.contracts import CollectionReader
from repository.database import _WRITER_LOCK, _connect

_INTELLIGENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS fact_verifications (
    collection_id TEXT NOT NULL CHECK (length(trim(collection_id)) > 0),
    fact_id TEXT NOT NULL CHECK (length(trim(fact_id)) > 0),
    document_id TEXT NOT NULL CHECK (length(trim(document_id)) > 0),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    status TEXT NOT NULL CHECK (status IN ('unverified', 'verified', 'rejected')),
    method TEXT NOT NULL CHECK (method IN ('deterministic_check', 'llm_check')),
    rationale TEXT NOT NULL CHECK (length(trim(rationale)) > 0),
    page_hash TEXT NOT NULL CHECK (length(trim(page_hash)) > 0),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (collection_id, fact_id)
) STRICT;

CREATE TABLE IF NOT EXISTS llm_facts (
    collection_id TEXT NOT NULL CHECK (length(trim(collection_id)) > 0),
    fact_id TEXT NOT NULL CHECK (length(trim(fact_id)) > 0),
    document_id TEXT NOT NULL CHECK (length(trim(document_id)) > 0),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
    page_hash TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (collection_id, fact_id)
) STRICT;

CREATE TABLE IF NOT EXISTS summaries (
    collection_id TEXT PRIMARY KEY CHECK (length(trim(collection_id)) > 0),
    corpus_fingerprint TEXT NOT NULL CHECK (length(trim(corpus_fingerprint)) > 0),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;

CREATE TABLE IF NOT EXISTS contradictions (
    collection_id TEXT PRIMARY KEY CHECK (length(trim(collection_id)) > 0),
    corpus_fingerprint TEXT NOT NULL CHECK (length(trim(corpus_fingerprint)) > 0),
    payload_json TEXT NOT NULL CHECK (json_valid(payload_json)),
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;

CREATE TABLE IF NOT EXISTS api_usage_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id TEXT NOT NULL CHECK (length(trim(collection_id)) > 0),
    operation TEXT NOT NULL CHECK (length(trim(operation)) > 0),
    model TEXT NOT NULL CHECK (length(trim(model)) > 0),
    prompt_tokens INTEGER NOT NULL CHECK (prompt_tokens >= 0),
    completion_tokens INTEGER NOT NULL CHECK (completion_tokens >= 0),
    estimated_cost_usd REAL NOT NULL CHECK (estimated_cost_usd >= 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
) STRICT;

CREATE INDEX IF NOT EXISTS idx_verifications_doc
    ON fact_verifications(collection_id, document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_llm_facts_doc
    ON llm_facts(collection_id, document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_api_usage_collection
    ON api_usage_log(collection_id, id);
"""

_STREAM_BATCH_SIZE = 256


class ApiUsageEntry(Contract):
    """Persisted API usage row scoped to a collection and operation."""

    usage_id: Count | None = None
    collection_id: NonBlank
    operation: NonBlank
    model: NonBlank
    prompt_tokens: Count
    completion_tokens: Count
    estimated_cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    created_at: NonBlank | None = None


class CollectionUsageTotals(Contract):
    """Aggregated token and cost totals for one collection."""

    collection_id: NonBlank
    request_count: Count
    prompt_tokens: Count
    completion_tokens: Count
    total_tokens: Count
    estimated_cost_usd: float = Field(default=0.0, ge=0, allow_inf_nan=False)


def _require_nonblank(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batched(iterable: Iterable, size: int) -> Iterator[list]:
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch


def list_collections(config: Config | IntelligenceConfig | None = None) -> tuple[CollectionSummary, ...]:
    """Read-only lookup of existing collections from Developer A's SQLite database."""
    if config is None:
        core_cfg = Config.from_env()
    elif isinstance(config, IntelligenceConfig):
        core_cfg = config.core
    else:
        core_cfg = config

    db_path = core_cfg.database_path
    if not db_path.is_file():
        return ()

    uri = f"file:{db_path.as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=10)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'collections'"
        ).fetchone()
        if table_exists is None:
            return ()
        rows = conn.execute(
            """
            SELECT
                c.collection_id,
                c.created_at,
                (SELECT COUNT(*) FROM documents d WHERE d.collection_id = c.collection_id),
                (SELECT COUNT(*) FROM pages p WHERE p.collection_id = c.collection_id AND p.status = 'processed'),
                (SELECT COUNT(*) FROM pages p WHERE p.collection_id = c.collection_id AND p.status = 'failed')
            FROM collections c
            ORDER BY c.created_at DESC, c.collection_id ASC
            """
        ).fetchall()

    return tuple(
        CollectionSummary(
            collection_id=row[0],
            created_at=row[1],
            documents_total=row[2],
            pages_processed=row[3],
            pages_failed=row[4],
        )
        for row in rows
    )


class IntelligenceStore:
    """Single-writer SQLite persistence for Developer B intelligence artifacts."""

    def __init__(self, config: IntelligenceConfig | None = None) -> None:
        self._config = config or IntelligenceConfig.from_env()
        self._path: Path = self._config.core.processed_dir / "intelligence.sqlite3"
        self._initialize_database()

    @property
    def config(self) -> IntelligenceConfig:
        return self._config

    @property
    def database_path(self) -> Path:
        return self._path

    def _initialize_database(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with _WRITER_LOCK, closing(_connect(self._path)) as conn:
                if conn.execute("PRAGMA journal_mode = WAL").fetchone() != ("wal",):
                    raise sqlite3.DatabaseError("WAL unavailable for intelligence database")
                with conn:
                    conn.executescript("BEGIN IMMEDIATE;\n" + _INTELLIGENCE_SCHEMA)
        except (OSError, sqlite3.Error) as exc:
            raise DatabaseInitializationError(f"Cannot initialize {self._path}: {exc}") from exc

    def _stream(self, sql: str, params: tuple[object, ...]) -> Iterator[tuple]:
        with closing(_connect(self._path)) as conn:
            cursor = conn.execute(sql, params)
            while True:
                batch = cursor.fetchmany(_STREAM_BATCH_SIZE)
                if not batch:
                    break
                yield from batch

    def _fetch_verification_statuses(
        self,
        collection_id: str,
        fact_ids: list[str],
    ) -> dict[str, str]:
        if not fact_ids:
            return {}
        placeholders = ",".join("?" for _ in fact_ids)
        sql = (
            f"SELECT fact_id, status FROM fact_verifications "
            f"WHERE collection_id = ? AND fact_id IN ({placeholders})"
        )
        with closing(_connect(self._path)) as conn:
            rows = conn.execute(sql, (collection_id, *fact_ids)).fetchall()
        return {row[0]: row[1] for row in rows}

    def save_verifications(
        self,
        collection_id: str,
        outcomes: Iterable[VerificationOutcome],
    ) -> None:
        """Persist or update verification outcomes for one collection atomically."""
        _require_nonblank(collection_id, "collection_id")
        seen: dict[str, VerificationOutcome] = {}
        for outcome in outcomes:
            if outcome.collection_id != collection_id:
                raise ValueError(
                    f"Verification {outcome.fact_id} belongs to {outcome.collection_id!r}, "
                    f"expected {collection_id!r}"
                )
            prev = seen.get(outcome.fact_id)
            if prev is not None and prev != outcome:
                raise ValueError(f"Conflicting duplicate verification for fact_id {outcome.fact_id!r}")
            seen[outcome.fact_id] = outcome
        if not seen:
            return

        now = _utc_now()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    """
                    INSERT INTO fact_verifications (
                        collection_id, fact_id, document_id, page_number,
                        status, method, rationale, page_hash, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(collection_id, fact_id) DO UPDATE SET
                        document_id = excluded.document_id,
                        page_number = excluded.page_number,
                        status = excluded.status,
                        method = excluded.method,
                        rationale = excluded.rationale,
                        page_hash = excluded.page_hash,
                        updated_at = excluded.updated_at
                    """,
                    [
                        (
                            item.collection_id,
                            item.fact_id,
                            item.document_id,
                            item.page_number,
                            item.status,
                            item.method,
                            item.rationale,
                            item.page_hash,
                            now,
                        )
                        for item in seen.values()
                    ],
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def get_verifications(self, collection_id: str) -> dict[str, VerificationOutcome]:
        """Return all persisted verification outcomes for a collection keyed by fact_id."""
        _require_nonblank(collection_id, "collection_id")
        sql = """
            SELECT collection_id, document_id, page_number, fact_id,
                   status, method, rationale, page_hash
            FROM fact_verifications
            WHERE collection_id = ?
            ORDER BY document_id, page_number, fact_id
        """
        outcomes: dict[str, VerificationOutcome] = {}
        for row in self._stream(sql, (collection_id,)):
            outcome = VerificationOutcome(
                collection_id=row[0],
                document_id=row[1],
                page_number=row[2],
                fact_id=row[3],
                status=row[4],
                method=row[5],
                rationale=row[6],
                page_hash=row[7],
            )
            outcomes[outcome.fact_id] = outcome
        return outcomes

    def save_llm_facts(
        self,
        collection_id: str,
        facts: Iterable[FactRecord],
        *,
        page_hashes: Mapping[tuple[str, int], str] | None = None,
    ) -> None:
        """Persist contextually extracted LLM facts while rejecting conflicting duplicate IDs."""
        _require_nonblank(collection_id, "collection_id")
        batch_map: dict[str, FactRecord] = {}
        for fact in facts:
            if fact.collection_id != collection_id:
                raise ValueError(
                    f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                    f"expected {collection_id!r}"
                )
            prev = batch_map.get(fact.fact_id)
            if prev is not None and prev != fact:
                raise ValueError(f"Conflicting duplicate fact_id {fact.fact_id!r} in batch")
            batch_map[fact.fact_id] = fact
        if not batch_map:
            return

        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing: dict[str, FactRecord] = {}
                for id_chunk in _batched(batch_map.keys(), _STREAM_BATCH_SIZE):
                    placeholders = ",".join("?" for _ in id_chunk)
                    rows = conn.execute(
                        f"SELECT fact_id, payload_json FROM llm_facts "
                        f"WHERE collection_id = ? AND fact_id IN ({placeholders})",
                        (collection_id, *id_chunk),
                    ).fetchall()
                    for fid, payload_json in rows:
                        existing[fid] = FactRecord.model_validate_json(payload_json)

                to_insert: list[tuple[str, str, str, int, str, str]] = []
                for fid, fact in batch_map.items():
                    if fid in existing:
                        if existing[fid] != fact:
                            raise ValueError(
                                f"Conflicting existing fact for collection={collection_id!r}, "
                                f"fact_id={fid!r}"
                            )
                        continue
                    page_hash = ""
                    if page_hashes is not None:
                        page_hash = page_hashes.get((fact.document_id, fact.page_number), "")
                    to_insert.append(
                        (
                            fact.collection_id,
                            fact.fact_id,
                            fact.document_id,
                            fact.page_number,
                            fact.model_dump_json(),
                            page_hash,
                        )
                    )

                if to_insert:
                    conn.executemany(
                        """
                        INSERT INTO llm_facts (
                            collection_id, fact_id, document_id, page_number, payload_json, page_hash
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        to_insert,
                    )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def iter_llm_facts(
        self,
        collection_id: str,
        *,
        document_id: str | None = None,
    ) -> Iterator[FactRecord]:
        """Stream stored LLM FactRecord values scoped to one collection."""
        _require_nonblank(collection_id, "collection_id")
        if document_id is not None:
            _require_nonblank(document_id, "document_id")
            sql = """
                SELECT payload_json
                FROM llm_facts
                WHERE collection_id = ? AND document_id = ?
                ORDER BY page_number, fact_id
            """
            params: tuple[object, ...] = (collection_id, document_id)
        else:
            sql = """
                SELECT payload_json
                FROM llm_facts
                WHERE collection_id = ?
                ORDER BY document_id, page_number, fact_id
            """
            params = (collection_id,)

        for (payload_json,) in self._stream(sql, params):
            fact = FactRecord.model_validate_json(payload_json)
            if fact.collection_id != collection_id:
                raise ValueError(
                    f"Stored fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                    f"expected {collection_id!r}"
                )
            yield fact

    def iter_merged_facts(
        self,
        reader: CollectionReader,
        *,
        document_id: str | None = None,
        include_rejected: bool = True,
    ) -> Iterator[FactRecord]:
        """Stream deterministic + LLM facts with verification overlays applied lazily."""
        collection_id = _require_nonblank(reader.collection_id, "collection_id")
        if document_id is not None:
            _require_nonblank(document_id, "document_id")

        seen_fact_ids: set[str] = set()

        for batch in _batched(reader.iter_facts(document_id=document_id), _STREAM_BATCH_SIZE):
            statuses = self._fetch_verification_statuses(
                collection_id, [fact.fact_id for fact in batch]
            )
            for fact in batch:
                if fact.collection_id != collection_id:
                    raise ValueError(
                        f"Reader fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                        f"expected {collection_id!r}"
                    )
                if fact.fact_id in seen_fact_ids:
                    continue
                seen_fact_ids.add(fact.fact_id)

                overlay = statuses.get(fact.fact_id)
                merged = (
                    fact.model_copy(update={"verification_status": overlay})
                    if overlay is not None and overlay != fact.verification_status
                    else fact
                )
                if not include_rejected and merged.verification_status == "rejected":
                    continue
                yield merged

        for batch in _batched(
            self.iter_llm_facts(collection_id, document_id=document_id), _STREAM_BATCH_SIZE
        ):
            unseen = [fact for fact in batch if fact.fact_id not in seen_fact_ids]
            if not unseen:
                continue
            statuses = self._fetch_verification_statuses(
                collection_id, [fact.fact_id for fact in unseen]
            )
            for fact in unseen:
                if fact.fact_id in seen_fact_ids:
                    continue
                seen_fact_ids.add(fact.fact_id)
                overlay = statuses.get(fact.fact_id)
                merged = (
                    fact.model_copy(update={"verification_status": overlay})
                    if overlay is not None and overlay != fact.verification_status
                    else fact
                )
                if not include_rejected and merged.verification_status == "rejected":
                    continue
                yield merged

    def save_summary(self, summary: CollectionSummaryReport) -> None:
        """Persist or replace the latest CollectionSummaryReport for a collection."""
        now = _utc_now()
        payload = summary.model_dump_json()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO summaries (collection_id, corpus_fingerprint, payload_json, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(collection_id) DO UPDATE SET
                        corpus_fingerprint = excluded.corpus_fingerprint,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (summary.collection_id, summary.corpus_fingerprint, payload, now),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def get_summary(self, collection_id: str) -> CollectionSummaryReport | None:
        """Load and validate the stored CollectionSummaryReport for a collection."""
        _require_nonblank(collection_id, "collection_id")
        with closing(_connect(self._path)) as conn:
            row = conn.execute(
                "SELECT payload_json FROM summaries WHERE collection_id = ?",
                (collection_id,),
            ).fetchone()
        if row is None:
            return None
        report = CollectionSummaryReport.model_validate_json(row[0])
        if report.collection_id != collection_id:
            raise ValueError(
                f"Stored summary belongs to {report.collection_id!r}, expected {collection_id!r}"
            )
        return report

    def save_contradictions(self, report: ContradictionReport) -> None:
        """Persist or replace the latest ContradictionReport for a collection."""
        now = _utc_now()
        payload = report.model_dump_json()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO contradictions (
                        collection_id, corpus_fingerprint, payload_json, updated_at
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(collection_id) DO UPDATE SET
                        corpus_fingerprint = excluded.corpus_fingerprint,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (report.collection_id, report.corpus_fingerprint, payload, now),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def get_contradictions(self, collection_id: str) -> ContradictionReport | None:
        """Load and validate the stored ContradictionReport for a collection."""
        _require_nonblank(collection_id, "collection_id")
        with closing(_connect(self._path)) as conn:
            row = conn.execute(
                "SELECT payload_json FROM contradictions WHERE collection_id = ?",
                (collection_id,),
            ).fetchone()
        if row is None:
            return None
        report = ContradictionReport.model_validate_json(row[0])
        if report.collection_id != collection_id:
            raise ValueError(
                f"Stored contradiction report belongs to {report.collection_id!r}, "
                f"expected {collection_id!r}"
            )
        return report

    def record_api_usage(
        self,
        collection_id: str,
        operation: str,
        usage: TokenUsage,
    ) -> int:
        """Append a single API usage event for a collection and return its row ID."""
        _require_nonblank(collection_id, "collection_id")
        _require_nonblank(operation, "operation")
        now = _utc_now()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO api_usage_log (
                        collection_id, operation, model,
                        prompt_tokens, completion_tokens, estimated_cost_usd, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        collection_id,
                        operation,
                        usage.model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.estimated_cost_usd,
                        now,
                    ),
                )
                row_id = int(cursor.lastrowid)
                conn.commit()
                return row_id
            except Exception:
                conn.rollback()
                raise

    def save_api_usage(self, entries: Iterable[ApiUsageEntry]) -> None:
        """Atomically persist a batch of ApiUsageEntry records."""
        items = list(entries)
        if not items:
            return
        now = _utc_now()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    """
                    INSERT INTO api_usage_log (
                        collection_id, operation, model,
                        prompt_tokens, completion_tokens, estimated_cost_usd, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            entry.collection_id,
                            entry.operation,
                            entry.model,
                            entry.prompt_tokens,
                            entry.completion_tokens,
                            entry.estimated_cost_usd,
                            entry.created_at or now,
                        )
                        for entry in items
                    ],
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def iter_api_usage(self, collection_id: str) -> Iterator[ApiUsageEntry]:
        """Stream API usage log rows for one collection in chronological order."""
        _require_nonblank(collection_id, "collection_id")
        sql = """
            SELECT id, collection_id, operation, model,
                   prompt_tokens, completion_tokens, estimated_cost_usd, created_at
            FROM api_usage_log
            WHERE collection_id = ?
            ORDER BY id
        """
        for row in self._stream(sql, (collection_id,)):
            yield ApiUsageEntry(
                usage_id=row[0],
                collection_id=row[1],
                operation=row[2],
                model=row[3],
                prompt_tokens=row[4],
                completion_tokens=row[5],
                estimated_cost_usd=row[6],
                created_at=row[7],
            )

    def get_api_usage_totals(self, collection_id: str) -> CollectionUsageTotals:
        """Return aggregated token counts and estimated cost for one collection."""
        _require_nonblank(collection_id, "collection_id")
        with closing(_connect(self._path)) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(prompt_tokens), 0),
                    COALESCE(SUM(completion_tokens), 0),
                    COALESCE(SUM(estimated_cost_usd), 0.0)
                FROM api_usage_log
                WHERE collection_id = ?
                """,
                (collection_id,),
            ).fetchone()
        prompt_tokens = int(row[1])
        completion_tokens = int(row[2])
        return CollectionUsageTotals(
            collection_id=collection_id,
            request_count=int(row[0]),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=float(row[3]),
        )
