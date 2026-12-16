"""Persistent, collection-isolated SQLite FTS5 BM25 keyword retrieval index."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Literal
from uuid import uuid4

from core.config import Config
from core.models import ChunkRecord, PageRecord
from intelligence.config import IntelligenceConfig
from intelligence.schemas import BM25SearchHit, RetrievalFilter
from repository.contracts import CollectionReader

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX path
    msvcrt = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

BM25_INDEX_FORMAT_VERSION = 1
BM25_TOKENIZER_VERSION = 1

_BM25_DIRNAME = "bm25"
_BM25_DB_FILENAME = "bm25.sqlite3"
_BM25_WRITER_LOCK = ".writer.lock"
_PAGE_CACHE_CAPACITY = 512
_MAX_QUERY_TOKENS = 64
_SQL_BATCH_SIZE = 256

_CURRENCY_PREFIX_MAP = {
    "$": "usd",
    "usd": "usd",
    "us$": "usd",
    "₹": "inr",
    "inr": "inr",
    "rs": "inr",
    "€": "eur",
    "eur": "eur",
    "£": "gbp",
    "gbp": "gbp",
    "¥": "jpy",
    "jpy": "jpy",
}

_STRUCTURED_TOKEN_RE = re.compile(
    r"""
    (?P<cur_prefix>(?:US\$|\$|₹|€|£|¥|\b(?:USD|INR|EUR|GBP|JPY)\b|\bRs\.?))\s*
        (?P<cur_num>\d[\d,]*(?:\.\d+)?(?:\s*[MBKmbk])?)\b
    | (?P<pct>\b\d[\d,]*(?:\.\d+)?)\s*%
    | (?P<bps>\b\d[\d,]*(?:\.\d+)?)\s*(?:bps|BPS)\b
    | (?P<date_iso>\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b)
    | (?P<date_slash>\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b)
    | (?P<abbr>(?:[A-Za-z]\.){2,}[A-Za-z]?)
    | (?P<compound>[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)+(?:\([A-Za-z0-9]+\))?)
    | (?P<subclause>\d[\d.]*\([A-Za-z0-9]+\))
    | (?P<number>\b\d[\d,]*(?:\.\d+)?(?:[A-Za-z]+)?\b)
    | (?P<word>[A-Za-z0-9]+)
    """,
    re.VERBOSE,
)

_BM25_SCHEMA = """
CREATE TABLE IF NOT EXISTS bm25_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    format_version INTEGER NOT NULL,
    tokenizer_version INTEGER NOT NULL,
    collection_id TEXT NOT NULL CHECK (length(trim(collection_id)) > 0),
    unit_count INTEGER NOT NULL CHECK (unit_count >= 0),
    corpus_fingerprint TEXT NOT NULL CHECK (length(trim(corpus_fingerprint)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS bm25_chunks (
    position INTEGER PRIMARY KEY CHECK (position >= 0),
    collection_id TEXT NOT NULL CHECK (length(trim(collection_id)) > 0),
    document_id TEXT NOT NULL CHECK (length(trim(document_id)) > 0),
    page_number INTEGER NOT NULL CHECK (page_number >= 1),
    chunk_id TEXT NOT NULL CHECK (length(trim(chunk_id)) > 0),
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    source_type TEXT NOT NULL CHECK (source_type IN ('chunk', 'table')),
    extraction_method TEXT CHECK (extraction_method IS NULL OR length(trim(extraction_method)) > 0),
    is_partial_page INTEGER NOT NULL CHECK (is_partial_page IN (0, 1)),
    page_status TEXT NOT NULL CHECK (page_status IN ('processed', 'failed', 'missing')),
    text TEXT NOT NULL CHECK (length(trim(text)) > 0),
    text_hash TEXT NOT NULL CHECK (length(trim(text_hash)) > 0)
) STRICT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_bm25_chunk_id
    ON bm25_chunks(chunk_id);

CREATE INDEX IF NOT EXISTS idx_bm25_filter
    ON bm25_chunks(document_id, page_number, source_type, extraction_method);

CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
    search_tokens,
    tokenize='unicode61 tokenchars _'
);
"""

_WORK_SCHEMA = """
CREATE TABLE IF NOT EXISTS partial_pages (
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    PRIMARY KEY (document_id, page_number)
) STRICT;

CREATE TABLE IF NOT EXISTS seen_live (
    chunk_id TEXT PRIMARY KEY CHECK (length(trim(chunk_id)) > 0),
    text_hash TEXT NOT NULL,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS remove_positions (
    position INTEGER PRIMARY KEY CHECK (position >= 0)
) STRICT;

CREATE TABLE IF NOT EXISTS upsert_chunks (
    chunk_id TEXT PRIMARY KEY CHECK (length(trim(chunk_id)) > 0)
) STRICT;
"""


class BM25IndexError(RuntimeError):
    """Base exception for BM25 keyword index construction, loading, update, or search."""


class BM25IndexNotFoundError(BM25IndexError, FileNotFoundError):
    """Requested collection BM25 index does not exist on disk."""


class CorruptBM25IndexError(BM25IndexError):
    """BM25 SQLite index is corrupt, inconsistent, or fails integrity checks."""


class BM25IndexCompatibilityError(BM25IndexError):
    """Persisted BM25 index belongs to a different collection or incompatible format."""


class BM25IndexConflictError(BM25IndexError):
    """Conflicting duplicate chunk_id encountered during BM25 indexing."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    if not hasattr(os, "O_RDONLY"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _unlink_sqlite_with_sidecars(path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        candidate = Path(f"{path}{suffix}")
        try:
            if candidate.exists():
                candidate.unlink()
        except OSError:
            pass


def _resolve_index_root(config: Config | IntelligenceConfig) -> Path:
    if isinstance(config, IntelligenceConfig):
        return config.core.index_dir
    return config.index_dir


def collection_bm25_index_dir(
    config: Config | IntelligenceConfig,
    collection_id: str,
) -> Path:
    """Return the collection-isolated filesystem directory for BM25 keyword indexes."""
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("collection_id must be a nonblank string")
    digest = hashlib.sha256(collection_id.encode("utf-8")).hexdigest()
    return _resolve_index_root(config) / digest / _BM25_DIRNAME


def _normalize_numeric_body(raw: str) -> tuple[str, str | None]:
    cleaned = re.sub(r"\s+", "", raw.replace(",", "")).lower()
    joined = cleaned.replace(".", "_")
    int_root: str | None = None
    if "." in cleaned:
        int_part = cleaned.split(".", 1)[0]
        if int_part.isdigit():
            int_root = int_part
    return joined, int_root


def _tokenize_impl(text: str, *, for_query: bool) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    tokens: list[str] = []
    for match in _STRUCTURED_TOKEN_RE.finditer(text):
        kind = match.lastgroup
        if kind in ("cur_prefix", "cur_num"):
            cur_raw = match.group("cur_prefix").strip().rstrip(".").lower()
            cur = _CURRENCY_PREFIX_MAP.get(cur_raw, "cur")
            num_joined, int_root = _normalize_numeric_body(match.group("cur_num"))
            if for_query:
                tokens.append(f"{cur}_{num_joined}")
                tokens.append(cur)
                tokens.append(f"num_{num_joined}")
            else:
                tokens.append(f"{cur}_{num_joined}")
                tokens.append(cur)
                tokens.append(f"num_{num_joined}")
                tokens.append(num_joined)
                if int_root:
                    tokens.append(int_root)
        elif kind == "pct":
            num_joined, int_root = _normalize_numeric_body(match.group("pct"))
            tokens.append(f"pct_{num_joined}")
            if not for_query:
                tokens.append(f"num_{num_joined}")
                tokens.append(num_joined)
                if int_root:
                    tokens.append(int_root)
        elif kind == "bps":
            num_joined, _ = _normalize_numeric_body(match.group("bps"))
            tokens.append(f"bps_{num_joined}")
            if not for_query:
                tokens.append("bps")
                tokens.append(f"num_{num_joined}")
                tokens.append(num_joined)
        elif kind in ("date_iso", "date_slash"):
            raw_date = match.group(kind)
            parts = [p.lower() for p in re.split(r"[-/]", raw_date) if p]
            joined_date = "_".join(parts)
            tokens.append(f"date_{joined_date}")
            if not for_query:
                tokens.append(joined_date)
                for part in parts:
                    if len(part) == 4 or int(part) > 0:
                        tokens.append(part)
        elif kind == "abbr":
            raw_abbr = match.group("abbr").lower()
            collapsed = raw_abbr.replace(".", "")
            if collapsed:
                tokens.append(collapsed)
                if not for_query:
                    underscored = "_".join(c for c in collapsed if c.isalnum())
                    if underscored and underscored != collapsed:
                        tokens.append(underscored)
        elif kind in ("compound", "subclause"):
            raw_val = match.group(kind).lower()
            parts = [p for p in re.split(r"[.\-/()]+", raw_val) if p]
            joined = "_".join(parts)
            if joined:
                tokens.append(joined)
                if not for_query:
                    if len(parts) >= 2 and all(p.isdigit() for p in parts):
                        tokens.append(f"num_{joined}")
                    if len(parts) >= 2 and not parts[-1].isdigit() and all(p.isdigit() for p in parts[:-1]):
                        sub_num = "_".join(parts[:-1])
                        tokens.append(sub_num)
                        tokens.append(f"num_{sub_num}")
                    for part in parts:
                        tokens.append(part)
        elif kind == "number":
            num_joined, int_root = _normalize_numeric_body(match.group("number"))
            if any(ch.isalpha() for ch in num_joined):
                tokens.append(num_joined)
                if not for_query:
                    lead_digits = re.match(r"^[0-9_]+", num_joined)
                    if lead_digits:
                        tokens.append(f"num_{lead_digits.group(0).rstrip('_')}")
            else:
                tokens.append(f"num_{num_joined}")
                if not for_query:
                    tokens.append(num_joined)
                    if int_root:
                        tokens.append(int_root)
        elif kind == "word":
            tokens.append(match.group("word").lower())

    return [tok for tok in tokens if tok]


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministically tokenize financial, legal, and general text for FTS5 indexing."""
    return _tokenize_impl(text, for_query=False)


def tokenize_query_for_bm25(query: str) -> list[str]:
    """Deterministically extract unique canonical FTS5 query tokens in order.

    ``BM25CollectionIndex.search()`` double-quotes these sanitized
    ``[a-z0-9_]+`` tokens and joins them with FTS5 ``OR`` inside a
    parameterized ``chunk_fts MATCH ?`` predicate. Multi-term queries therefore
    recall chunks matching any canonical query term while FTS5 BM25 scoring
    ranks chunks matching more or rarer terms ahead of partial matches.
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for tok in _tokenize_impl(query, for_query=True):
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
            if len(ordered) >= _MAX_QUERY_TOKENS:
                break
    return ordered


def _open_lock_fd(lock_path: Path) -> int:
    return os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)


def _lock_exclusive_blocking(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)


def _unlock_fd(fd: int) -> None:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
    elif msvcrt is not None:  # pragma: no cover - Windows fallback
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def _bm25_writer_lock(bm25_dir: Path) -> Iterator[Path]:
    bm25_dir.mkdir(parents=True, exist_ok=True)
    lock_path = bm25_dir / _BM25_WRITER_LOCK
    fd = _open_lock_fd(lock_path)
    acquired = False
    try:
        _lock_exclusive_blocking(fd)
        acquired = True
        yield lock_path
    finally:
        if acquired:
            _unlock_fd(fd)
        os.close(fd)


def _connect_sqlite(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, isolation_level=None)
        conn.execute("PRAGMA query_only = ON")
    else:
        conn = sqlite3.connect(path, isolation_level=None)
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _init_bm25_db(path: Path) -> sqlite3.Connection:
    conn = _connect_sqlite(path, read_only=False)
    conn.executescript(_BM25_SCHEMA)
    return conn


def _finalize_cleanup(conn_holder: list[sqlite3.Connection | None]) -> None:
    if conn_holder and conn_holder[0] is not None:
        try:
            conn_holder[0].close()
        except sqlite3.Error:
            pass
        conn_holder[0] = None


def _batched(iterable: Iterable[ChunkRecord], size: int) -> Iterator[list[ChunkRecord]]:
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch


class _BoundedPageCache:
    """Bounded LRU cache for PageRecord and partial-page metadata lookups during BM25 indexing."""

    def __init__(
        self,
        reader: CollectionReader,
        *,
        work_conn: sqlite3.Connection | None = None,
        capacity: int = _PAGE_CACHE_CAPACITY,
    ) -> None:
        self._reader = reader
        self._work_conn = work_conn
        self._capacity = max(1, capacity)
        self._cache: OrderedDict[tuple[str, int], tuple[PageRecord | None, bool]] = OrderedDict()

    def get(self, document_id: str, page_number: int) -> tuple[PageRecord | None, bool]:
        key = (document_id, page_number)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        try:
            page = self._reader.get_page(document_id, page_number)
        except KeyError:
            page = None
        else:
            if page.collection_id != self._reader.collection_id:
                raise ValueError(
                    f"Page {(document_id, page_number)} belongs to {page.collection_id!r}, "
                    f"expected {self._reader.collection_id!r}"
                )

        is_partial = False
        if self._work_conn is not None:
            row = self._work_conn.execute(
                "SELECT 1 FROM partial_pages WHERE document_id = ? AND page_number = ? LIMIT 1",
                (document_id, page_number),
            ).fetchone()
            is_partial = row is not None
        elif page is not None and page.extraction_method and "partial" in page.extraction_method.lower():
            is_partial = True

        entry = (page, is_partial)
        self._cache[key] = entry
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        return entry


def _populate_partial_pages(
    work_conn: sqlite3.Connection,
    reader: CollectionReader,
    *,
    expected_collection_id: str,
    batch_size: int = _SQL_BATCH_SIZE,
) -> None:
    """Stream non-ingestion ProcessingErrors into disk-backed partial_pages in bounded batches."""
    err_iter = iter(reader.iter_errors())
    while raw_errs := list(islice(err_iter, batch_size)):
        rows: list[tuple[str, int]] = []
        for err in raw_errs:
            if err.collection_id != expected_collection_id:
                raise ValueError(
                    f"ProcessingError {err.error_id} belongs to {err.collection_id!r}, "
                    f"expected {expected_collection_id!r}"
                )
            if err.document_id is not None and err.page_number is not None and err.stage != "ingestion":
                rows.append((err.document_id, err.page_number))
        if rows:
            work_conn.execute("BEGIN IMMEDIATE")
            try:
                work_conn.executemany(
                    "INSERT OR IGNORE INTO partial_pages (document_id, page_number) VALUES (?, ?)",
                    rows,
                )
                work_conn.commit()
            except Exception:
                work_conn.rollback()
                raise


def _verify_bm25_db(
    db_path: Path,
    *,
    expected_collection_id: str,
    verify_sqlite_integrity: bool = False,
) -> tuple[sqlite3.Connection, int, str, str, str]:
    try:
        conn = _connect_sqlite(db_path, read_only=True)
    except sqlite3.Error as exc:
        raise CorruptBM25IndexError(f"Cannot open BM25 database {db_path}: {exc}") from exc

    try:
        if verify_sqlite_integrity:
            integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
            if integrity_rows != [("ok",)]:
                raise CorruptBM25IndexError(
                    f"SQLite integrity_check failed for {db_path}: {integrity_rows!r}"
                )

        state_row = conn.execute(
            """
            SELECT format_version, tokenizer_version, collection_id, unit_count,
                   corpus_fingerprint, created_at, updated_at
            FROM bm25_state
            WHERE id = 1
            """
        ).fetchone()
        if state_row is None:
            raise CorruptBM25IndexError(f"BM25 index state missing in {db_path}.")

        fmt_ver, tok_ver, stored_col, unit_count, corpus_fp, created_at, updated_at = state_row
        if int(fmt_ver) != BM25_INDEX_FORMAT_VERSION:
            raise BM25IndexCompatibilityError(
                f"Unsupported BM25 format_version {fmt_ver}; expected {BM25_INDEX_FORMAT_VERSION}."
            )
        if int(tok_ver) != BM25_TOKENIZER_VERSION:
            raise BM25IndexCompatibilityError(
                f"Incompatible BM25 tokenizer_version {tok_ver}; expected {BM25_TOKENIZER_VERSION}."
            )
        if str(stored_col) != expected_collection_id:
            raise BM25IndexCompatibilityError(
                f"BM25 index belongs to collection {stored_col!r}, cannot load for {expected_collection_id!r}."
            )

        chunk_count = int(conn.execute("SELECT COUNT(*) FROM bm25_chunks").fetchone()[0])
        if chunk_count != int(unit_count):
            raise CorruptBM25IndexError(
                f"BM25 chunk count ({chunk_count}) disagrees with recorded unit_count ({unit_count})."
            )
        fts_count = int(conn.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0])
        if fts_count != chunk_count:
            raise CorruptBM25IndexError(
                f"BM25 FTS5 row count ({fts_count}) disagrees with chunk count ({chunk_count})."
            )
        if verify_sqlite_integrity:
            orphan_chunk = conn.execute(
                """
                SELECT m.position FROM bm25_chunks AS m
                LEFT JOIN chunk_fts AS f ON f.rowid = m.position
                WHERE f.rowid IS NULL
                LIMIT 1
                """
            ).fetchone()
            if orphan_chunk is not None:
                raise CorruptBM25IndexError(
                    f"BM25 chunk position {orphan_chunk[0]} missing corresponding chunk_fts rowid."
                )
        bad_col = conn.execute(
            "SELECT collection_id, chunk_id FROM bm25_chunks WHERE collection_id != ? LIMIT 1",
            (expected_collection_id,),
        ).fetchone()
        if bad_col is not None:
            raise CorruptBM25IndexError(
                f"Cross-collection chunk {bad_col[1]} ({bad_col[0]!r}) detected in BM25 index."
            )

        return conn, chunk_count, str(corpus_fp), str(created_at), str(updated_at)
    except (BM25IndexCompatibilityError, CorruptBM25IndexError):
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise CorruptBM25IndexError(f"Corrupt BM25 database {db_path}: {exc}") from exc


def _validate_staged_bm25_db(
    staging_path: Path,
    *,
    expected_collection_id: str,
) -> None:
    """Validate a closed, fsynced staged BM25 database before atomic activation."""
    ro_conn, _, _, _, _ = _verify_bm25_db(
        staging_path,
        expected_collection_id=expected_collection_id,
        verify_sqlite_integrity=True,
    )
    ro_conn.close()


def _activate_staged_bm25_db(
    staging_path: Path,
    final_db_path: Path,
    bm25_dir: Path,
) -> None:
    """Atomically replace the active BM25 database with the validated staging file."""
    _fsync_dir(bm25_dir)
    os.replace(staging_path, final_db_path)
    _fsync_dir(bm25_dir)


def _fetch_bm25_sigs_by_ids(
    conn: sqlite3.Connection,
    table: Literal["bm25_chunks", "seen_live"],
    chunk_ids: Sequence[str],
) -> dict[str, tuple[str, str, int, int]]:
    """Batch-fetch chunk identity signatures for <= _SQL_BATCH_SIZE slices."""
    found: dict[str, tuple[str, str, int, int]] = {}
    for idx in range(0, len(chunk_ids), _SQL_BATCH_SIZE):
        slice_ids = chunk_ids[idx : idx + _SQL_BATCH_SIZE]
        if not slice_ids:
            continue
        placeholders = ",".join("?" for _ in slice_ids)
        rows = conn.execute(
            f"SELECT chunk_id, text_hash, document_id, page_number, chunk_index FROM {table} WHERE chunk_id IN ({placeholders})",
            tuple(slice_ids),
        ).fetchall()
        for r in rows:
            found[str(r[0])] = (str(r[1]), str(r[2]), int(r[3]), int(r[4]))
    return found


def _fetch_bm25_positions_by_ids(
    conn: sqlite3.Connection,
    chunk_ids: Sequence[str],
) -> dict[str, tuple[int, str, str, int, int]]:
    """Batch-fetch existing chunk positions and identity signatures from bm25_chunks."""
    found: dict[str, tuple[int, str, str, int, int]] = {}
    for idx in range(0, len(chunk_ids), _SQL_BATCH_SIZE):
        slice_ids = chunk_ids[idx : idx + _SQL_BATCH_SIZE]
        if not slice_ids:
            continue
        placeholders = ",".join("?" for _ in slice_ids)
        rows = conn.execute(
            f"SELECT chunk_id, position, text_hash, document_id, page_number, chunk_index FROM bm25_chunks WHERE chunk_id IN ({placeholders})",
            tuple(slice_ids),
        ).fetchall()
        for r in rows:
            found[str(r[0])] = (int(r[1]), str(r[2]), str(r[3]), int(r[4]), int(r[5]))
    return found


def _fetch_chunk_id_set(
    conn: sqlite3.Connection,
    table: Literal["upsert_chunks", "bm25_chunks"],
    chunk_ids: Sequence[str],
) -> set[str]:
    """Batch-fetch matching chunk_id values for at most one streaming batch."""
    found: set[str] = set()
    for idx in range(0, len(chunk_ids), _SQL_BATCH_SIZE):
        slice_ids = chunk_ids[idx : idx + _SQL_BATCH_SIZE]
        if not slice_ids:
            continue
        placeholders = ",".join("?" for _ in slice_ids)
        rows = conn.execute(
            f"SELECT chunk_id FROM {table} WHERE chunk_id IN ({placeholders})",
            tuple(slice_ids),
        ).fetchall()
        for r in rows:
            found.add(str(r[0]))
    return found


class BM25CollectionIndex:
    """Persistent, collection-scoped SQLite FTS5 BM25 keyword retrieval index."""

    def __init__(
        self,
        *,
        collection_id: str,
        bm25_dir: Path,
        unit_count: int,
        corpus_fingerprint: str,
        created_at: str,
        updated_at: str,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        self._collection_id = collection_id
        self._bm25_dir = bm25_dir
        self._unit_count = unit_count
        self._corpus_fingerprint = corpus_fingerprint
        self._created_at = created_at
        self._updated_at = updated_at
        self._conn_holder: list[sqlite3.Connection | None] = [conn]
        self._finalizer = weakref.finalize(self, _finalize_cleanup, self._conn_holder)

    def close(self) -> None:
        """Close open SQLite handle cleanly."""
        self._finalizer()

    def __enter__(self) -> BM25CollectionIndex:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def collection_id(self) -> str:
        return self._collection_id

    @property
    def bm25_dir(self) -> Path:
        return self._bm25_dir

    @property
    def unit_count(self) -> int:
        return self._unit_count

    @property
    def corpus_fingerprint(self) -> str:
        return self._corpus_fingerprint

    @property
    def created_at(self) -> str:
        return self._created_at

    @property
    def updated_at(self) -> str:
        return self._updated_at

    @classmethod
    def exists(cls, config: Config | IntelligenceConfig, collection_id: str) -> bool:
        return (collection_bm25_index_dir(config, collection_id) / _BM25_DB_FILENAME).is_file()

    def has_chunk(self, chunk_id: str) -> bool:
        if self._unit_count == 0 or self._conn_holder[0] is None:
            return False
        row = self._conn_holder[0].execute(
            "SELECT 1 FROM bm25_chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        return row is not None

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        filters: RetrievalFilter | None = None,
    ) -> tuple[BM25SearchHit, ...]:
        """Search indexed chunks using FTS5 BM25 with OR-joined sanitized query tokens.

        Canonical tokens produced by ``tokenize_query_for_bm25(query)`` are
        double-quoted and joined with ``OR`` in a parameterized ``chunk_fts
        MATCH ?`` predicate so partial-term matches are recalled while FTS5 BM25
        ranks chunks with more matching terms (and lower negative raw ``bm25``
        scores) ahead of single-term matches. Raw query operators such as
        ``AND``/``OR``/``NOT``/``NEAR``/wildcards are never interpreted as FTS5
        syntax.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonblank string")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if self._unit_count == 0 or self._conn_holder[0] is None:
            return ()

        query_tokens = tokenize_query_for_bm25(query)
        if not query_tokens:
            return ()
        # Double-quoted canonical [a-z0-9_]+ tokens joined with OR; lower FTS5 bm25() = higher relevance.
        match_expr = " OR ".join(f'"{tok}"' for tok in query_tokens)

        clauses: list[str] = ["chunk_fts MATCH ?", "m.collection_id = ?"]
        params: list[object] = [match_expr, self._collection_id]

        if filters is not None:
            if filters.document_ids is not None:
                placeholders = ",".join("?" for _ in filters.document_ids)
                clauses.append(f"m.document_id IN ({placeholders})")
                params.extend(filters.document_ids)
            if filters.min_page is not None:
                clauses.append("m.page_number >= ?")
                params.append(filters.min_page)
            if filters.max_page is not None:
                clauses.append("m.page_number <= ?")
                params.append(filters.max_page)
            if filters.source_types is not None:
                placeholders = ",".join("?" for _ in filters.source_types)
                clauses.append(f"m.source_type IN ({placeholders})")
                params.extend(filters.source_types)
            if filters.extraction_methods is not None:
                placeholders = ",".join("?" for _ in filters.extraction_methods)
                clauses.append(f"m.extraction_method IN ({placeholders})")
                params.extend(filters.extraction_methods)

        params.append(top_k)
        # SQLite FTS5 bm25() returns lower (more negative) values for better matches, so ORDER BY ASC.
        sql = f"""
            SELECT m.collection_id, m.document_id, m.page_number, m.chunk_id, m.chunk_index,
                   m.source_type, m.extraction_method, m.is_partial_page, m.page_status,
                   m.text, bm25(chunk_fts) AS raw_bm25
            FROM chunk_fts
            JOIN bm25_chunks AS m ON m.position = chunk_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY raw_bm25 ASC, m.document_id ASC, m.page_number ASC, m.chunk_index ASC, m.chunk_id ASC
            LIMIT ?
        """
        rows = self._conn_holder[0].execute(sql, tuple(params)).fetchall()

        hits: list[BM25SearchHit] = []
        for rank_idx, row in enumerate(rows, start=1):
            row_col = str(row[0])
            if row_col != self._collection_id:
                raise CorruptBM25IndexError(
                    f"Cross-collection row {row[3]} ({row_col!r}) returned for {self._collection_id!r}."
                )
            raw_bm25 = float(row[10])
            positive_score = max(0.0, -raw_bm25)
            hits.append(
                BM25SearchHit(
                    collection_id=row_col,
                    document_id=str(row[1]),
                    page_number=int(row[2]),
                    chunk_id=str(row[3]),
                    chunk_index=int(row[4]),
                    source_id=str(row[3]),
                    source_type=row[5],
                    bm25_score=raw_bm25,
                    score=positive_score,
                    rank=rank_idx,
                    snippet=str(row[9]),
                    extraction_method=row[6],
                    is_partial_page=bool(row[7]),
                    page_status=row[8],
                )
            )
        return tuple(hits)

    @classmethod
    def load(
        cls,
        config: Config | IntelligenceConfig,
        collection_id: str,
    ) -> BM25CollectionIndex:
        """Load and validate an existing collection-isolated BM25 index."""
        if not isinstance(collection_id, str) or not collection_id.strip():
            raise ValueError("collection_id must be a nonblank string")
        bm25_dir = collection_bm25_index_dir(config, collection_id)
        db_path = bm25_dir / _BM25_DB_FILENAME
        if not db_path.is_file():
            raise BM25IndexNotFoundError(
                f"BM25 index not found for collection {collection_id!r} at {db_path}."
            )
        conn, count, corpus_fp, created_at, updated_at = _verify_bm25_db(
            db_path,
            expected_collection_id=collection_id,
        )
        return cls(
            collection_id=collection_id,
            bm25_dir=bm25_dir,
            unit_count=count,
            corpus_fingerprint=corpus_fp,
            created_at=created_at,
            updated_at=updated_at,
            conn=conn,
        )

    @classmethod
    def build_from_reader(
        cls,
        reader: CollectionReader,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
    ) -> BM25CollectionIndex:
        """Stream ChunkRecords lazily from reader in bounded batches and build FTS5 index atomically."""
        bm25_dir = collection_bm25_index_dir(config, reader.collection_id)
        with _bm25_writer_lock(bm25_dir):
            return cls._build_from_reader_locked(
                reader,
                config,
                bm25_dir=bm25_dir,
                batch_size=batch_size,
            )

    @classmethod
    def _build_from_reader_locked(
        cls,
        reader: CollectionReader,
        config: IntelligenceConfig,
        *,
        bm25_dir: Path,
        batch_size: int | None = None,
    ) -> BM25CollectionIndex:
        collection_id = reader.collection_id
        effective_batch = batch_size if batch_size is not None else config.embedding_batch_size
        if type(effective_batch) is not int or effective_batch < 1:
            raise ValueError("batch_size must be a positive integer.")

        bm25_dir.mkdir(parents=True, exist_ok=True)
        final_db_path = bm25_dir / _BM25_DB_FILENAME
        staging_path = bm25_dir / f".staging_bm25_{os.getpid()}_{uuid4().hex[:8]}.sqlite3"
        work_dir = tempfile.mkdtemp(prefix="ledis_bm25_build_work_")
        work_db_path = Path(work_dir) / "work.sqlite3"

        now_iso = _utc_now()
        next_pos = 0
        fingerprint_hasher = hashlib.sha256()
        conn: sqlite3.Connection | None = None
        work_conn: sqlite3.Connection | None = None

        try:
            work_conn = _connect_sqlite(work_db_path, read_only=False)
            work_conn.executescript(_WORK_SCHEMA)
            _populate_partial_pages(
                work_conn,
                reader,
                expected_collection_id=collection_id,
            )
            page_cache = _BoundedPageCache(reader, work_conn=work_conn)
            conn = _init_bm25_db(staging_path)

            for raw_batch in _batched(reader.iter_chunks(), effective_batch):
                chunk_rows: list[tuple[object, ...]] = []
                fts_rows: list[tuple[int, str]] = []
                batch_seen: dict[str, tuple[str, str, int, int]] = {}
                batch_sigs: list[tuple[ChunkRecord, str, tuple[str, str, int, int]]] = []
                unique_ids_in_batch: list[str] = []

                for chunk in raw_batch:
                    if chunk.collection_id != collection_id:
                        raise ValueError(
                            f"Chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, "
                            f"expected {collection_id!r}."
                        )
                    t_hash = _sha256_text(chunk.text)
                    sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)
                    existing_in_batch = batch_seen.get(chunk.chunk_id)
                    if existing_in_batch is not None:
                        if existing_in_batch != sig:
                            raise BM25IndexConflictError(
                                f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in collection {collection_id!r}."
                            )
                        continue
                    batch_seen[chunk.chunk_id] = sig
                    batch_sigs.append((chunk, t_hash, sig))
                    unique_ids_in_batch.append(chunk.chunk_id)

                existing_in_db = _fetch_bm25_sigs_by_ids(
                    conn,
                    "bm25_chunks",
                    unique_ids_in_batch,
                )

                for chunk, t_hash, sig in batch_sigs:
                    existing_sig = existing_in_db.get(chunk.chunk_id)
                    if existing_sig is not None:
                        if existing_sig == sig:
                            continue
                        raise BM25IndexConflictError(
                            f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in collection {collection_id!r}."
                        )

                    page_rec, is_partial = page_cache.get(chunk.document_id, chunk.page_number)
                    if page_rec is None:
                        logger.warning(
                            "Missing source PageRecord for (%s, %s, p.%s) during BM25 indexing.",
                            collection_id,
                            chunk.document_id,
                            chunk.page_number,
                        )
                        page_status: Literal["processed", "failed", "missing"] = "missing"
                        ext_method: str | None = None
                    else:
                        page_status = page_rec.status
                        ext_method = page_rec.extraction_method

                    search_tokens = " ".join(tokenize_for_bm25(chunk.text))
                    chunk_rows.append(
                        (
                            next_pos,
                            chunk.collection_id,
                            chunk.document_id,
                            chunk.page_number,
                            chunk.chunk_id,
                            chunk.chunk_index,
                            "chunk",
                            ext_method,
                            int(is_partial),
                            page_status,
                            chunk.text,
                            t_hash,
                        )
                    )
                    fts_rows.append((next_pos, search_tokens))
                    fingerprint_hasher.update(
                        (
                            f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                            f"{chunk.chunk_index}\t{t_hash}\n"
                        ).encode("utf-8")
                    )
                    next_pos += 1

                if chunk_rows:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        conn.executemany(
                            """
                            INSERT INTO bm25_chunks (
                                position, collection_id, document_id, page_number, chunk_id, chunk_index,
                                source_type, extraction_method, is_partial_page, page_status, text, text_hash
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            chunk_rows,
                        )
                        conn.executemany(
                            "INSERT INTO chunk_fts(rowid, search_tokens) VALUES (?, ?)",
                            fts_rows,
                        )
                        conn.commit()
                    except Exception:
                        conn.rollback()
                        raise

            corpus_fp = (
                f"empty:{fingerprint_hasher.hexdigest()}"
                if next_pos == 0
                else fingerprint_hasher.hexdigest()
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO bm25_state (
                        id, format_version, tokenizer_version, collection_id,
                        unit_count, corpus_fingerprint, created_at, updated_at
                    )
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        BM25_INDEX_FORMAT_VERSION,
                        BM25_TOKENIZER_VERSION,
                        collection_id,
                        next_pos,
                        corpus_fp,
                        now_iso,
                        now_iso,
                    ),
                )
                conn.execute("INSERT INTO chunk_fts(chunk_fts) VALUES ('integrity-check')")
                conn.commit()
            except Exception:
                conn.rollback()
                raise

            work_conn.close()
            work_conn = None
            conn.close()
            conn = None

            _fsync_file(staging_path)
            _validate_staged_bm25_db(
                staging_path,
                expected_collection_id=collection_id,
            )
            _activate_staged_bm25_db(staging_path, final_db_path, bm25_dir)
            return cls.load(config, collection_id)
        finally:
            if work_conn is not None:
                try:
                    work_conn.close()
                except sqlite3.Error:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            _unlink_sqlite_with_sidecars(staging_path)
            shutil.rmtree(work_dir, ignore_errors=True)

    @classmethod
    def update_from_reader(
        cls,
        reader: CollectionReader,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
        force_rebuild: bool = False,
    ) -> BM25CollectionIndex:
        """Incrementally add, update, or remove chunks transactionally while skipping unchanged chunks."""
        collection_id = reader.collection_id
        effective_batch = batch_size if batch_size is not None else config.embedding_batch_size
        if type(effective_batch) is not int or effective_batch < 1:
            raise ValueError("batch_size must be a positive integer.")

        bm25_dir = collection_bm25_index_dir(config, collection_id)
        db_path = bm25_dir / _BM25_DB_FILENAME

        with _bm25_writer_lock(bm25_dir):
            if force_rebuild or not db_path.is_file():
                return cls._build_from_reader_locked(
                    reader,
                    config,
                    bm25_dir=bm25_dir,
                    batch_size=effective_batch,
                )

            try:
                ro_conn, existing_count, stored_fp, _, _ = _verify_bm25_db(
                    db_path,
                    expected_collection_id=collection_id,
                )
            except BM25IndexCompatibilityError:
                return cls._build_from_reader_locked(
                    reader,
                    config,
                    bm25_dir=bm25_dir,
                    batch_size=effective_batch,
                )
            ro_conn.close()

            work_dir = tempfile.mkdtemp(prefix="ledis_bm25_verify_")
            work_db_path = Path(work_dir) / "work.sqlite3"
            work_conn: sqlite3.Connection | None = None
            read_existing: sqlite3.Connection | None = None
            rw_conn: sqlite3.Connection | None = None

            live_hasher = hashlib.sha256()
            live_count = 0

            try:
                work_conn = _connect_sqlite(work_db_path, read_only=False)
                work_conn.executescript(_WORK_SCHEMA)
                _populate_partial_pages(
                    work_conn,
                    reader,
                    expected_collection_id=collection_id,
                )

                read_existing = _connect_sqlite(db_path, read_only=True)
                for raw_batch in _batched(reader.iter_chunks(), effective_batch):
                    batch_seen: dict[str, tuple[str, str, int, int]] = {}
                    batch_candidates: list[tuple[ChunkRecord, str, tuple[str, str, int, int]]] = []
                    candidate_ids: list[str] = []

                    for chunk in raw_batch:
                        if chunk.collection_id != collection_id:
                            raise ValueError(
                                f"Chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, "
                                f"expected {collection_id!r}."
                            )
                        t_hash = _sha256_text(chunk.text)
                        sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)
                        intra_sig = batch_seen.get(chunk.chunk_id)
                        if intra_sig is not None:
                            if intra_sig != sig:
                                raise BM25IndexConflictError(
                                    f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in reader for {collection_id!r}."
                                )
                            continue
                        batch_seen[chunk.chunk_id] = sig
                        batch_candidates.append((chunk, t_hash, sig))
                        candidate_ids.append(chunk.chunk_id)

                    seen_sigs = _fetch_bm25_sigs_by_ids(work_conn, "seen_live", candidate_ids)
                    unseen_candidates: list[tuple[ChunkRecord, str, tuple[str, str, int, int]]] = []
                    unseen_ids: list[str] = []
                    for chunk, t_hash, sig in batch_candidates:
                        prior_sig = seen_sigs.get(chunk.chunk_id)
                        if prior_sig is not None:
                            if prior_sig != sig:
                                raise BM25IndexConflictError(
                                    f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in reader for {collection_id!r}."
                                )
                            continue
                        unseen_candidates.append((chunk, t_hash, sig))
                        unseen_ids.append(chunk.chunk_id)

                    if not unseen_candidates:
                        continue

                    existing_rows = _fetch_bm25_positions_by_ids(read_existing, unseen_ids)
                    seen_live_rows: list[tuple[str, str, str, int, int]] = []
                    remove_pos_rows: list[tuple[int]] = []
                    upsert_rows: list[tuple[str]] = []

                    for chunk, t_hash, sig in unseen_candidates:
                        live_count += 1
                        live_hasher.update(
                            (
                                f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                                f"{chunk.chunk_index}\t{t_hash}\n"
                            ).encode("utf-8")
                        )
                        seen_live_rows.append(
                            (
                                chunk.chunk_id,
                                t_hash,
                                chunk.document_id,
                                chunk.page_number,
                                chunk.chunk_index,
                            )
                        )
                        old = existing_rows.get(chunk.chunk_id)
                        if old is None:
                            upsert_rows.append((chunk.chunk_id,))
                        else:
                            old_pos, old_sig = old[0], (old[1], old[2], old[3], old[4])
                            if old_sig != sig:
                                remove_pos_rows.append((old_pos,))
                                upsert_rows.append((chunk.chunk_id,))

                    work_conn.execute("BEGIN IMMEDIATE")
                    try:
                        work_conn.executemany(
                            "INSERT INTO seen_live (chunk_id, text_hash, document_id, page_number, chunk_index) VALUES (?, ?, ?, ?, ?)",
                            seen_live_rows,
                        )
                        if remove_pos_rows:
                            work_conn.executemany(
                                "INSERT OR IGNORE INTO remove_positions (position) VALUES (?)",
                                remove_pos_rows,
                            )
                        if upsert_rows:
                            work_conn.executemany(
                                "INSERT OR IGNORE INTO upsert_chunks (chunk_id) VALUES (?)",
                                upsert_rows,
                            )
                        work_conn.commit()
                    except Exception:
                        work_conn.rollback()
                        raise

                read_existing.close()
                read_existing = None

                live_fingerprint = (
                    f"empty:{live_hasher.hexdigest()}" if live_count == 0 else live_hasher.hexdigest()
                )

                # Record deleted chunk positions into disk-backed remove_positions via SQL join.
                work_conn.execute("ATTACH DATABASE ? AS existing_db", (str(db_path),))
                attached_existing = True
                try:
                    work_conn.execute("BEGIN IMMEDIATE")
                    try:
                        work_conn.execute(
                            """
                            INSERT OR IGNORE INTO remove_positions (position)
                            SELECT e.position
                            FROM existing_db.bm25_chunks AS e
                            WHERE NOT EXISTS (
                                SELECT 1 FROM main.seen_live AS s WHERE s.chunk_id = e.chunk_id
                            )
                            """
                        )
                        work_conn.commit()
                    except Exception:
                        work_conn.rollback()
                        raise
                finally:
                    if attached_existing:
                        work_conn.execute("DETACH DATABASE existing_db")

                remove_count = int(
                    work_conn.execute("SELECT COUNT(*) FROM remove_positions").fetchone()[0]
                )
                upsert_count = int(
                    work_conn.execute("SELECT COUNT(*) FROM upsert_chunks").fetchone()[0]
                )

                if (
                    remove_count == 0
                    and upsert_count == 0
                    and live_count == existing_count
                    and live_fingerprint == stored_fp
                ):
                    work_conn.close()
                    work_conn = None
                    return cls.load(config, collection_id)

                now_iso = _utc_now()
                page_cache = _BoundedPageCache(reader, work_conn=work_conn)
                rw_conn = _connect_sqlite(db_path, read_only=False)
                rw_conn.execute("BEGIN IMMEDIATE")
                try:
                    last_pos = -1
                    while True:
                        pos_batch = [
                            int(r[0])
                            for r in work_conn.execute(
                                "SELECT position FROM remove_positions WHERE position > ? ORDER BY position ASC LIMIT ?",
                                (last_pos, _SQL_BATCH_SIZE),
                            ).fetchall()
                        ]
                        if not pos_batch:
                            break
                        last_pos = pos_batch[-1]
                        placeholders = ",".join("?" for _ in pos_batch)
                        rw_conn.execute(
                            f"DELETE FROM chunk_fts WHERE rowid IN ({placeholders})",
                            tuple(pos_batch),
                        )
                        rw_conn.execute(
                            f"DELETE FROM bm25_chunks WHERE position IN ({placeholders})",
                            tuple(pos_batch),
                        )

                    max_pos_row = rw_conn.execute(
                        "SELECT COALESCE(MAX(position), -1) FROM bm25_chunks"
                    ).fetchone()
                    next_pos = int(max_pos_row[0]) + 1

                    if upsert_count > 0:
                        for raw_batch in _batched(reader.iter_chunks(), effective_batch):
                            batch_unique: list[ChunkRecord] = []
                            batch_seen_ids: set[str] = set()
                            for chunk in raw_batch:
                                if chunk.collection_id != collection_id:
                                    continue
                                if chunk.chunk_id in batch_seen_ids:
                                    continue
                                batch_seen_ids.add(chunk.chunk_id)
                                batch_unique.append(chunk)

                            if not batch_unique:
                                continue

                            batch_ids = [c.chunk_id for c in batch_unique]
                            needed_ids = _fetch_chunk_id_set(work_conn, "upsert_chunks", batch_ids)
                            if not needed_ids:
                                continue
                            already_written = _fetch_chunk_id_set(rw_conn, "bm25_chunks", list(needed_ids))

                            chunk_rows: list[tuple[object, ...]] = []
                            fts_rows: list[tuple[int, str]] = []
                            for chunk in batch_unique:
                                if chunk.chunk_id not in needed_ids or chunk.chunk_id in already_written:
                                    continue
                                page_rec, is_partial = page_cache.get(
                                    chunk.document_id,
                                    chunk.page_number,
                                )
                                if page_rec is None:
                                    page_status: Literal["processed", "failed", "missing"] = "missing"
                                    ext_method: str | None = None
                                else:
                                    page_status = page_rec.status
                                    ext_method = page_rec.extraction_method
                                t_hash = _sha256_text(chunk.text)
                                search_tokens = " ".join(tokenize_for_bm25(chunk.text))
                                chunk_rows.append(
                                    (
                                        next_pos,
                                        chunk.collection_id,
                                        chunk.document_id,
                                        chunk.page_number,
                                        chunk.chunk_id,
                                        chunk.chunk_index,
                                        "chunk",
                                        ext_method,
                                        int(is_partial),
                                        page_status,
                                        chunk.text,
                                        t_hash,
                                    )
                                )
                                fts_rows.append((next_pos, search_tokens))
                                next_pos += 1

                            if chunk_rows:
                                rw_conn.executemany(
                                    """
                                    INSERT INTO bm25_chunks (
                                        position, collection_id, document_id, page_number, chunk_id, chunk_index,
                                        source_type, extraction_method, is_partial_page, page_status, text, text_hash
                                    )
                                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    chunk_rows,
                                )
                                rw_conn.executemany(
                                    "INSERT INTO chunk_fts(rowid, search_tokens) VALUES (?, ?)",
                                    fts_rows,
                                )

                    final_count = int(rw_conn.execute("SELECT COUNT(*) FROM bm25_chunks").fetchone()[0])
                    if final_count != live_count:
                        raise CorruptBM25IndexError(
                            f"BM25 incremental update count mismatch ({final_count} != {live_count})."
                        )
                    rw_conn.execute(
                        """
                        UPDATE bm25_state
                        SET unit_count = ?, corpus_fingerprint = ?, updated_at = ?
                        WHERE id = 1
                        """,
                        (final_count, live_fingerprint, now_iso),
                    )
                    rw_conn.execute("INSERT INTO chunk_fts(chunk_fts) VALUES ('integrity-check')")
                    rw_conn.commit()
                except Exception:
                    rw_conn.rollback()
                    raise
                finally:
                    rw_conn.close()
                    rw_conn = None

                work_conn.close()
                work_conn = None
                _fsync_file(db_path)
                _fsync_dir(bm25_dir)
                return cls.load(config, collection_id)
            finally:
                if read_existing is not None:
                    try:
                        read_existing.close()
                    except sqlite3.Error:
                        pass
                if work_conn is not None:
                    try:
                        work_conn.close()
                    except sqlite3.Error:
                        pass
                if rw_conn is not None:
                    try:
                        rw_conn.close()
                    except sqlite3.Error:
                        pass
                shutil.rmtree(work_dir, ignore_errors=True)


def build_or_load_bm25_index(
    reader: CollectionReader,
    config: IntelligenceConfig,
    *,
    force_rebuild: bool = False,
    batch_size: int | None = None,
) -> BM25CollectionIndex:
    """Load an existing compatible BM25 index or build/update it from CollectionReader."""
    return BM25CollectionIndex.update_from_reader(
        reader,
        config,
        batch_size=batch_size,
        force_rebuild=force_rebuild,
    )


def search_bm25_index(
    index: BM25CollectionIndex,
    query: str,
    *,
    top_k: int = 8,
    filters: RetrievalFilter | None = None,
) -> tuple[BM25SearchHit, ...]:
    """Functional helper mirroring vector retrieval search calls."""
    return index.search(query, top_k=top_k, filters=filters)
