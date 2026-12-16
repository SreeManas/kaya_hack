"""Independent SQLite persistence for Developer B intelligence artifacts."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from datetime import datetime, timezone
from itertools import chain, islice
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

logger = logging.getLogger(__name__)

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
    page_hash TEXT CHECK (page_hash IS NULL OR length(trim(page_hash)) > 0),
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
_PAGE_HASH_CACHE_SIZE = 256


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


class StaleArtifactReport(Contract):
    """Observable summary of stale or missing-hash verifications and LLM facts."""

    collection_id: NonBlank
    stale_verification_fact_ids: tuple[NonBlank, ...] = ()
    stale_llm_fact_ids: tuple[NonBlank, ...] = ()
    missing_hash_llm_fact_ids: tuple[NonBlank, ...] = ()

    @property
    def has_stale_artifacts(self) -> bool:
        """Return True if any verification or LLM fact is stale or missing a page hash."""
        return bool(self.stale_verification_fact_ids or self.stale_llm_fact_ids)


def compute_page_hash(page_text: str) -> str:
    """Compute the deterministic SHA-256 hex digest for exact source page text."""
    if not isinstance(page_text, str):
        raise TypeError("page_text must be a string")
    return hashlib.sha256(page_text.encode("utf-8")).hexdigest()


def _require_nonblank(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonblank")
    return value


def _is_valid_hash(value: str | None) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _batched(iterable: Iterable, size: int) -> Iterator[list]:
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch


class _PageHashCache:
    """Bounded LRU lookup of current source page hashes from a CollectionReader."""

    def __init__(self, reader: CollectionReader, *, max_entries: int = _PAGE_HASH_CACHE_SIZE) -> None:
        self._reader = reader
        self._max_entries = max(1, max_entries)
        self._cache: OrderedDict[tuple[str, int], str | None] = OrderedDict()

    def get_hash(self, document_id: str, page_number: int) -> str | None:
        key = (document_id, page_number)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        try:
            page = self._reader.get_page(document_id, page_number)
        except KeyError:
            page_hash: str | None = None
        else:
            if page.collection_id != self._reader.collection_id:
                raise ValueError(
                    f"Page {(document_id, page_number)} belongs to {page.collection_id!r}, "
                    f"expected {self._reader.collection_id!r}"
                )
            page_hash = compute_page_hash(page.text) if page.status == "processed" else None

        self._cache[key] = page_hash
        if len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return page_hash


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

    def _fetch_verifications_for_batch(
        self,
        collection_id: str,
        fact_ids: list[str],
    ) -> dict[str, tuple[str, str]]:
        if not fact_ids:
            return {}
        placeholders = ",".join("?" for _ in fact_ids)
        sql = (
            f"SELECT fact_id, status, page_hash FROM fact_verifications "
            f"WHERE collection_id = ? AND fact_id IN ({placeholders})"
        )
        with closing(_connect(self._path)) as conn:
            rows = conn.execute(sql, (collection_id, *fact_ids)).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def save_verifications(
        self,
        collection_id: str,
        outcomes: Iterable[VerificationOutcome],
    ) -> None:
        """Persist or update verification outcomes for one collection in bounded atomic batches."""
        _require_nonblank(collection_id, "collection_id")
        batches = _batched(outcomes, _STREAM_BATCH_SIZE)
        first_batch = next(batches, None)
        if not first_batch:
            return

        now = _utc_now()
        seen_digests: dict[str, str] = {}
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for batch in chain((first_batch,), batches):
                    unique_rows: dict[str, VerificationOutcome] = {}
                    for outcome in batch:
                        if outcome.collection_id != collection_id:
                            raise ValueError(
                                f"Verification {outcome.fact_id} belongs to {outcome.collection_id!r}, "
                                f"expected {collection_id!r}"
                            )
                        digest = hashlib.sha256(outcome.model_dump_json().encode("utf-8")).hexdigest()
                        prev_digest = seen_digests.get(outcome.fact_id)
                        if prev_digest is not None:
                            if prev_digest != digest:
                                raise ValueError(
                                    f"Conflicting duplicate verification for fact_id {outcome.fact_id!r}"
                                )
                            continue
                        seen_digests[outcome.fact_id] = digest
                        unique_rows[outcome.fact_id] = outcome

                    if unique_rows:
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
                                for item in unique_rows.values()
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
        reader: CollectionReader | None = None,
    ) -> None:
        """Persist LLM facts in bounded batches inside one transaction, rejecting conflicts."""
        _require_nonblank(collection_id, "collection_id")
        if reader is not None and reader.collection_id != collection_id:
            raise ValueError(
                f"Reader belongs to {reader.collection_id!r}, expected {collection_id!r}"
            )
        if page_hashes is not None:
            for key, value in page_hashes.items():
                _require_nonblank(value, f"page_hashes[{key!r}]")

        batches = _batched(facts, _STREAM_BATCH_SIZE)
        first_batch = next(batches, None)
        if not first_batch:
            return

        page_hash_cache = _PageHashCache(reader) if reader is not None else None

        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for batch in chain((first_batch,), batches):
                    batch_map: dict[str, FactRecord] = {}
                    for fact in batch:
                        if fact.collection_id != collection_id:
                            raise ValueError(
                                f"Fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                                f"expected {collection_id!r}"
                            )
                        prev = batch_map.get(fact.fact_id)
                        if prev is not None and prev != fact:
                            raise ValueError(
                                f"Conflicting duplicate fact_id {fact.fact_id!r} in batch"
                            )
                        batch_map[fact.fact_id] = fact

                    placeholders = ",".join("?" for _ in batch_map)
                    rows = conn.execute(
                        f"SELECT fact_id, payload_json, page_hash FROM llm_facts "
                        f"WHERE collection_id = ? AND fact_id IN ({placeholders})",
                        (collection_id, *batch_map.keys()),
                    ).fetchall()
                    existing: dict[str, tuple[FactRecord, str | None]] = {
                        fid: (FactRecord.model_validate_json(payload_json), stored_hash)
                        for fid, payload_json, stored_hash in rows
                    }

                    to_insert: list[tuple[str, str, str, int, str, str | None]] = []
                    for fid, fact in batch_map.items():
                        page_key = (fact.document_id, fact.page_number)
                        resolved_hash: str | None = None
                        if page_hashes is not None and page_key in page_hashes:
                            resolved_hash = page_hashes[page_key]
                        elif page_hash_cache is not None:
                            resolved_hash = page_hash_cache.get_hash(*page_key)

                        if fid in existing:
                            existing_fact, _ = existing[fid]
                            if existing_fact != fact:
                                raise ValueError(
                                    f"Conflicting existing fact for collection={collection_id!r}, "
                                    f"fact_id={fid!r}"
                                )
                            # Preserve the original stored page_hash; never refresh stale facts implicitly.
                            continue

                        to_insert.append(
                            (
                                fact.collection_id,
                                fact.fact_id,
                                fact.document_id,
                                fact.page_number,
                                fact.model_dump_json(),
                                resolved_hash,
                            )
                        )

                    if to_insert:
                        conn.executemany(
                            """
                            INSERT INTO llm_facts (
                                collection_id, fact_id, document_id, page_number,
                                payload_json, page_hash
                            )
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            to_insert,
                        )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def replace_page_llm_facts(
        self,
        collection_id: str,
        document_id: str,
        page_number: int,
        facts: Iterable[FactRecord],
        *,
        page_hash: str | None = None,
        reader: CollectionReader | None = None,
    ) -> None:
        """Atomically replace re-extracted LLM facts for one exact page."""
        _require_nonblank(collection_id, "collection_id")
        _require_nonblank(document_id, "document_id")
        if type(page_number) is not int or page_number < 1:
            raise ValueError("page_number must be an integer >= 1")
        if reader is not None and reader.collection_id != collection_id:
            raise ValueError(
                f"Reader belongs to {reader.collection_id!r}, expected {collection_id!r}"
            )
        if page_hash is not None:
            _require_nonblank(page_hash, "page_hash")

        resolved_hash = page_hash
        if resolved_hash is None and reader is not None:
            resolved_hash = _PageHashCache(reader, max_entries=1).get_hash(document_id, page_number)

        batches = _batched(facts, _STREAM_BATCH_SIZE)
        first_batch = next(batches, None)

        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                old_ids = [
                    row[0]
                    for row in conn.execute(
                        "SELECT fact_id FROM llm_facts WHERE collection_id = ? AND document_id = ? AND page_number = ?",
                        (collection_id, document_id, page_number),
                    ).fetchall()
                ]
                for id_chunk in _batched(old_ids, _STREAM_BATCH_SIZE):
                    placeholders = ",".join("?" for _ in id_chunk)
                    conn.execute(
                        f"DELETE FROM fact_verifications WHERE collection_id = ? AND fact_id IN ({placeholders})",
                        (collection_id, *id_chunk),
                    )
                conn.execute(
                    "DELETE FROM llm_facts WHERE collection_id = ? AND document_id = ? AND page_number = ?",
                    (collection_id, document_id, page_number),
                )

                if first_batch:
                    for batch in chain((first_batch,), batches):
                        batch_map: dict[str, FactRecord] = {}
                        for fact in batch:
                            if (fact.collection_id, fact.document_id, fact.page_number) != (
                                collection_id,
                                document_id,
                                page_number,
                            ):
                                raise ValueError(
                                    f"Fact {fact.fact_id} citation {(fact.collection_id, fact.document_id, fact.page_number)} "
                                    f"does not match {(collection_id, document_id, page_number)}"
                                )
                            prev = batch_map.get(fact.fact_id)
                            if prev is not None and prev != fact:
                                raise ValueError(
                                    f"Conflicting duplicate fact_id {fact.fact_id!r} in replacement batch"
                                )
                            batch_map[fact.fact_id] = fact

                        placeholders = ",".join("?" for _ in batch_map)
                        existing_rows = conn.execute(
                            f"SELECT fact_id, payload_json FROM llm_facts "
                            f"WHERE collection_id = ? AND fact_id IN ({placeholders})",
                            (collection_id, *batch_map.keys()),
                        ).fetchall()
                        for fid, payload_json in existing_rows:
                            if FactRecord.model_validate_json(payload_json) != batch_map[fid]:
                                raise ValueError(
                                    f"Conflicting existing fact for collection={collection_id!r}, "
                                    f"fact_id={fid!r}"
                                )

                        existing_ids = {fid for fid, _ in existing_rows}
                        to_insert = [
                            (
                                fact.collection_id,
                                fact.fact_id,
                                fact.document_id,
                                fact.page_number,
                                fact.model_dump_json(),
                                resolved_hash,
                            )
                            for fid, fact in batch_map.items()
                            if fid not in existing_ids
                        ]
                        if to_insert:
                            conn.executemany(
                                """
                                INSERT INTO llm_facts (
                                    collection_id, fact_id, document_id, page_number,
                                    payload_json, page_hash
                                )
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                to_insert,
                            )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def _iter_llm_fact_rows(
        self,
        collection_id: str,
        *,
        document_id: str | None = None,
    ) -> Iterator[tuple[FactRecord, str | None]]:
        _require_nonblank(collection_id, "collection_id")
        if document_id is not None:
            _require_nonblank(document_id, "document_id")
            sql = """
                SELECT payload_json, page_hash
                FROM llm_facts
                WHERE collection_id = ? AND document_id = ?
                ORDER BY page_number, fact_id
            """
            params: tuple[object, ...] = (collection_id, document_id)
        else:
            sql = """
                SELECT payload_json, page_hash
                FROM llm_facts
                WHERE collection_id = ?
                ORDER BY document_id, page_number, fact_id
            """
            params = (collection_id,)

        for payload_json, stored_hash in self._stream(sql, params):
            fact = FactRecord.model_validate_json(payload_json)
            if fact.collection_id != collection_id:
                raise ValueError(
                    f"Stored fact {fact.fact_id} belongs to {fact.collection_id!r}, "
                    f"expected {collection_id!r}"
                )
            normalized_hash = stored_hash if _is_valid_hash(stored_hash) else None
            yield fact, normalized_hash

    def iter_llm_facts(
        self,
        collection_id: str,
        *,
        document_id: str | None = None,
    ) -> Iterator[FactRecord]:
        """Stream stored LLM FactRecord values scoped to one collection."""
        for fact, _ in self._iter_llm_fact_rows(collection_id, document_id=document_id):
            yield fact

    def find_stale_facts(
        self,
        reader: CollectionReader,
        *,
        document_id: str | None = None,
    ) -> StaleArtifactReport:
        """Inspect persisted verifications and LLM facts for stale or missing page hashes."""
        collection_id = _require_nonblank(reader.collection_id, "collection_id")
        if document_id is not None:
            _require_nonblank(document_id, "document_id")
            ver_sql = """
                SELECT fact_id, document_id, page_number, page_hash
                FROM fact_verifications
                WHERE collection_id = ? AND document_id = ?
                ORDER BY page_number, fact_id
            """
            llm_sql = """
                SELECT fact_id, document_id, page_number, page_hash
                FROM llm_facts
                WHERE collection_id = ? AND document_id = ?
                ORDER BY page_number, fact_id
            """
            params: tuple[object, ...] = (collection_id, document_id)
        else:
            ver_sql = """
                SELECT fact_id, document_id, page_number, page_hash
                FROM fact_verifications
                WHERE collection_id = ?
                ORDER BY document_id, page_number, fact_id
            """
            llm_sql = """
                SELECT fact_id, document_id, page_number, page_hash
                FROM llm_facts
                WHERE collection_id = ?
                ORDER BY document_id, page_number, fact_id
            """
            params = (collection_id,)

        page_hashes = _PageHashCache(reader)
        stale_verifications: list[str] = []
        for fact_id, doc_id, page_num, stored_hash in self._stream(ver_sql, params):
            current_hash = page_hashes.get_hash(doc_id, page_num)
            if current_hash is None or not _is_valid_hash(stored_hash) or stored_hash != current_hash:
                stale_verifications.append(fact_id)

        stale_llm: list[str] = []
        missing_hash_llm: list[str] = []
        for fact_id, doc_id, page_num, stored_hash in self._stream(llm_sql, params):
            if not _is_valid_hash(stored_hash):
                stale_llm.append(fact_id)
                missing_hash_llm.append(fact_id)
                continue
            current_hash = page_hashes.get_hash(doc_id, page_num)
            if current_hash is None or stored_hash != current_hash:
                stale_llm.append(fact_id)

        return StaleArtifactReport(
            collection_id=collection_id,
            stale_verification_fact_ids=tuple(stale_verifications),
            stale_llm_fact_ids=tuple(stale_llm),
            missing_hash_llm_fact_ids=tuple(missing_hash_llm),
        )

    def iter_merged_facts(
        self,
        reader: CollectionReader,
        *,
        document_id: str | None = None,
        include_rejected: bool = True,
    ) -> Iterator[FactRecord]:
        """Stream fresh deterministic + LLM facts with hash-validated verification overlays."""
        collection_id = _require_nonblank(reader.collection_id, "collection_id")
        if document_id is not None:
            _require_nonblank(document_id, "document_id")

        page_hashes = _PageHashCache(reader)
        seen_fact_ids: set[str] = set()

        for batch in _batched(reader.iter_facts(document_id=document_id), _STREAM_BATCH_SIZE):
            verifications = self._fetch_verifications_for_batch(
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

                merged = fact
                stored_ver = verifications.get(fact.fact_id)
                if stored_ver is not None:
                    stored_status, stored_hash = stored_ver
                    current_hash = page_hashes.get_hash(fact.document_id, fact.page_number)
                    if current_hash is not None and _is_valid_hash(stored_hash) and stored_hash == current_hash:
                        if stored_status != fact.verification_status:
                            merged = fact.model_copy(update={"verification_status": stored_status})
                    else:
                        logger.warning(
                            "Ignoring stale verification outcome for fact %s on (%s, %s)",
                            fact.fact_id,
                            fact.document_id,
                            fact.page_number,
                        )

                if not include_rejected and merged.verification_status == "rejected":
                    continue
                yield merged

        for batch in _batched(
            self._iter_llm_fact_rows(collection_id, document_id=document_id),
            _STREAM_BATCH_SIZE,
        ):
            fresh_facts: list[tuple[FactRecord, str]] = []
            for fact, stored_hash in batch:
                if fact.fact_id in seen_fact_ids:
                    continue
                current_hash = page_hashes.get_hash(fact.document_id, fact.page_number)
                if current_hash is None or not _is_valid_hash(stored_hash) or stored_hash != current_hash:
                    logger.warning(
                        "Excluding stale or unhashed LLM fact %s on (%s, %s)",
                        fact.fact_id,
                        fact.document_id,
                        fact.page_number,
                    )
                    continue
                fresh_facts.append((fact, current_hash))

            if not fresh_facts:
                continue

            verifications = self._fetch_verifications_for_batch(
                collection_id, [fact.fact_id for fact, _ in fresh_facts]
            )
            for fact, current_hash in fresh_facts:
                if fact.fact_id in seen_fact_ids:
                    continue
                seen_fact_ids.add(fact.fact_id)

                merged = fact
                stored_ver = verifications.get(fact.fact_id)
                if stored_ver is not None:
                    stored_status, stored_ver_hash = stored_ver
                    if _is_valid_hash(stored_ver_hash) and stored_ver_hash == current_hash:
                        if stored_status != fact.verification_status:
                            merged = fact.model_copy(update={"verification_status": stored_status})
                    else:
                        logger.warning(
                            "Ignoring stale verification outcome for LLM fact %s on (%s, %s)",
                            fact.fact_id,
                            fact.document_id,
                            fact.page_number,
                        )
                        if fact.verification_status != "unverified":
                            merged = fact.model_copy(update={"verification_status": "unverified"})
                elif fact.verification_status != "unverified":
                    merged = fact.model_copy(update={"verification_status": "unverified"})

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
        """Atomically persist ApiUsageEntry records in bounded batches."""
        batches = _batched(entries, _STREAM_BATCH_SIZE)
        first_batch = next(batches, None)
        if not first_batch:
            return
        now = _utc_now()
        with _WRITER_LOCK, closing(_connect(self._path)) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for batch in chain((first_batch,), batches):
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
                            for entry in batch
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
