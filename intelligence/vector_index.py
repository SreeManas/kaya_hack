"""Persistent, collection-isolated FAISS IndexFlatIP store with crash-safe generation commits."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import sqlite3
import tempfile
import time
import weakref
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX path
    msvcrt = None  # type: ignore[assignment]

import faiss
import numpy as np
from pydantic import Field, ValidationError, model_validator

from core.config import Config
from core.models import ChunkRecord, Contract, Count, NonBlank, PageNumber, PageRecord, PageSource
from intelligence.config import IntelligenceConfig
from intelligence.embeddings import (
    EmbeddingProvider,
    KNOWN_EMBEDDING_DIMENSIONS,
    normalize_embeddings,
    resolve_embedding_dimension,
)
from intelligence.schemas import RetrievalFilter, VectorSearchHit
from repository.contracts import CollectionReader

logger = logging.getLogger(__name__)

LEGACY_VECTOR_INDEX_FORMAT_VERSION = 1
VECTOR_INDEX_FORMAT_VERSION = 2
VECTOR_ACTIVE_POINTER_VERSION = 1

_META_DB_FILENAME = "metadata.sqlite3"
_LEGACY_META_FILENAME = "corpus_meta.jsonl"
_FAISS_FILENAME = "vector.faiss"
_MANIFEST_FILENAME = "manifest.json"
_ACTIVE_POINTER_FILENAME = "active.json"
_WRITER_LOCK_FILENAME = ".writer.lock"
_READER_LOCK_FILENAME = ".reader.lock"
_GENERATIONS_DIRNAME = "generations"
_GEN_SEQ_PATTERN = re.compile(r"^gen_(\d+)_[0-9a-f]+$")
_HASH_CHUNK_BYTES = 65_536
_PAGE_CACHE_CAPACITY = 512
_WINDOWS_READER_SLOTS = 256

_METADATA_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunk_metadata (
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

CREATE UNIQUE INDEX IF NOT EXISTS idx_chunk_meta_id
    ON chunk_metadata(chunk_id);

CREATE INDEX IF NOT EXISTS idx_chunk_meta_filter
    ON chunk_metadata(document_id, page_number, source_type, extraction_method);
"""

_TEMP_SEEN_SCHEMA = """
CREATE TABLE seen_live (
    chunk_id TEXT PRIMARY KEY CHECK (length(trim(chunk_id)) > 0),
    text_hash TEXT NOT NULL,
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL
) STRICT;
"""


class VectorIndexError(RuntimeError):
    """Base error for vector index construction, validation, loading, or search."""


class VectorIndexNotFoundError(VectorIndexError, FileNotFoundError):
    """Requested collection vector index does not exist on disk."""


class CorruptVectorIndexError(VectorIndexError):
    """Persisted FAISS, metadata, manifest, or active pointer is corrupt or fails checksum."""


class VectorIndexCompatibilityError(VectorIndexError):
    """Persisted index disagrees on collection_id, embedding_model, dimension, or format version."""


class VectorIndexConflictError(VectorIndexError):
    """Conflicting update encountered for an already-indexed permanent chunk_id or generation."""


class StaleVectorIndexWriteError(VectorIndexConflictError):
    """Attempted save from an index instance whose base generation is no longer active."""


class VectorChunkMetadata(PageSource):
    """One persisted chunk metadata row aligned to a 0-based FAISS vector position."""

    position: Count
    chunk_id: NonBlank
    chunk_index: Count
    source_type: Literal["chunk", "table"] = "chunk"
    extraction_method: NonBlank | None = None
    is_partial_page: bool = False
    page_status: Literal["processed", "failed", "missing"] = "processed"
    text: NonBlank
    text_hash: NonBlank

    def to_search_hit(self, *, score: float, rank: int) -> VectorSearchHit:
        """Convert persisted chunk metadata into a public VectorSearchHit contract."""
        return VectorSearchHit(
            collection_id=self.collection_id,
            document_id=self.document_id,
            page_number=self.page_number,
            chunk_id=self.chunk_id,
            chunk_index=self.chunk_index,
            source_id=self.chunk_id,
            source_type=self.source_type,
            score=score,
            rank=rank,
            snippet=self.text,
            extraction_method=self.extraction_method,
            is_partial_page=self.is_partial_page,
            page_status=self.page_status,
        )


class VectorIndexManifest(Contract):
    """Integrity and compatibility manifest for a collection FAISS generation."""

    format_version: int = Field(default=VECTOR_INDEX_FORMAT_VERSION, ge=1)
    collection_id: NonBlank
    embedding_model: NonBlank
    dimension: Count
    unit_count: Count
    corpus_fingerprint: NonBlank
    created_at: NonBlank
    updated_at: NonBlank
    metadata_sha256: NonBlank
    faiss_sha256: NonBlank | None = None
    generation_id: NonBlank | None = None
    metadata_format: Literal["sqlite", "jsonl"] = "sqlite"

    @model_validator(mode="after")
    def validate_manifest_consistency(self) -> VectorIndexManifest:
        if self.unit_count == 0:
            if self.faiss_sha256 is not None:
                raise ValueError("Empty index cannot reference a faiss_sha256 checksum")
        else:
            if self.dimension < 1:
                raise ValueError("Non-empty index requires dimension >= 1")
            if self.faiss_sha256 is None:
                raise ValueError("Non-empty index requires faiss_sha256 checksum")
        return self


class ActiveGenerationPointer(Contract):
    """Atomic commit marker pointing to the active self-contained index generation."""

    pointer_version: int = Field(default=VECTOR_ACTIVE_POINTER_VERSION, ge=1)
    collection_id: NonBlank
    active_generation: NonBlank
    generation_seq: int = Field(ge=1)
    format_version: int = Field(default=VECTOR_INDEX_FORMAT_VERSION, ge=1)
    committed_at: NonBlank


@dataclass(frozen=True, slots=True)
class AddEmbeddingsResult:
    """Summary of chunks added and identical duplicates skipped during indexing."""

    added: int
    skipped_duplicates: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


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


def _init_metadata_db(path: Path) -> sqlite3.Connection:
    conn = _connect_sqlite(path, read_only=False)
    conn.executescript(_METADATA_SCHEMA)
    return conn


def _copy_sqlite_db(src_conn: sqlite3.Connection, dst_path: Path) -> sqlite3.Connection:
    dst_conn = _connect_sqlite(dst_path, read_only=False)
    src_conn.backup(dst_conn)
    return dst_conn


def _write_and_fsync_text(path: Path, content: str) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())


def _open_lock_fd(lock_path: Path) -> int:
    return os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)


def _try_lock_exclusive(fd: int) -> bool:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    return True  # pragma: no cover


def _lock_exclusive_blocking(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)


def _try_lock_shared(fd: int) -> bool:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
    if msvcrt is not None:  # pragma: no cover - Windows fallback
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    return True  # pragma: no cover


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
def _collection_writer_lock(index_dir: Path) -> Iterator[Path]:
    """Acquire an OS-level cross-process exclusive lock on <collection_index_dir>/.writer.lock."""
    index_dir.mkdir(parents=True, exist_ok=True)
    lock_path = index_dir / _WRITER_LOCK_FILENAME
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


@asynccontextmanager
async def _async_collection_writer_lock(index_dir: Path) -> AsyncIterator[Path]:
    """Acquire OS cross-process exclusive lock without blocking the event loop."""
    index_dir.mkdir(parents=True, exist_ok=True)
    lock_path = index_dir / _WRITER_LOCK_FILENAME
    fd = _open_lock_fd(lock_path)
    acquired = False
    try:
        while not _try_lock_exclusive(fd):
            await asyncio.sleep(0.005)
        acquired = True
        yield lock_path
    finally:
        if acquired:
            _unlock_fd(fd)
        os.close(fd)


def _try_acquire_reader_lease(gen_dir: Path) -> tuple[int, int]:
    """Fail-closed acquisition of a shared (POSIX) or slotted (Windows) OS reader lease."""
    if fcntl is None and msvcrt is None:  # pragma: no cover
        raise VectorIndexError("OS file locking backend unavailable; cannot safely acquire reader lease.")

    lock_path = gen_dir / _READER_LOCK_FILENAME
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            fd = _open_lock_fd(lock_path)
        except OSError as exc:
            last_exc = exc
            if attempt < 4:
                time.sleep(0.002)
                continue
            raise VectorIndexError(
                f"Failed to open reader lease file at {lock_path}: {exc}"
            ) from exc

        try:
            if fcntl is not None:
                if _try_lock_shared(fd):
                    return (fd, -1)
            elif msvcrt is not None:  # pragma: no cover - Windows slotted reader leases
                for slot in range(_WINDOWS_READER_SLOTS):
                    try:
                        os.lseek(fd, slot, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        return (fd, slot)
                    except OSError:
                        continue
            os.close(fd)
        except Exception as exc:
            try:
                os.close(fd)
            except OSError:
                pass
            last_exc = exc
        if attempt < 4:
            time.sleep(0.002)

    raise VectorIndexError(
        f"Failed to acquire reader lease for generation directory {gen_dir}"
        + (f": {last_exc}" if last_exc is not None else ".")
    )


def _release_reader_lease(lease: tuple[int, int] | None) -> None:
    if lease is None:
        return
    fd, slot = lease
    try:
        if fcntl is not None:
            _unlock_fd(fd)
        elif msvcrt is not None:  # pragma: no cover - Windows fallback
            try:
                os.lseek(fd, slot, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _has_active_reader(gen_dir: Path) -> bool:
    lock_path = gen_dir / _READER_LOCK_FILENAME
    if not lock_path.is_file():
        return False
    try:
        fd = _open_lock_fd(lock_path)
    except OSError:
        return True  # Fail safe: do not delete if lock status cannot be verified
    if fcntl is not None:
        acquired = False
        try:
            acquired = _try_lock_exclusive(fd)
            return not acquired
        finally:
            if acquired:
                _unlock_fd(fd)
            try:
                os.close(fd)
            except OSError:
                pass
    if msvcrt is not None:  # pragma: no cover - Windows slotted reader probe
        acquired = False
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, _WINDOWS_READER_SLOTS)
            acquired = True
            return False
        except OSError:
            return True
        finally:
            if acquired:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, _WINDOWS_READER_SLOTS)
                except OSError:
                    pass
            try:
                os.close(fd)
            except OSError:
                pass
    try:  # pragma: no cover
        os.close(fd)
    except OSError:
        pass
    return True


def _finalize_cleanup(
    conn_holder: list[sqlite3.Connection | None],
    temp_dir: str | None,
    lease_holder: list[tuple[int, int] | None] | None = None,
) -> None:
    if conn_holder and conn_holder[0] is not None:
        try:
            conn_holder[0].close()
        except sqlite3.Error:
            pass
        conn_holder[0] = None
    if lease_holder and lease_holder[0] is not None:
        _release_reader_lease(lease_holder[0])
        lease_holder[0] = None
    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _resolve_index_root(config: Config | IntelligenceConfig) -> Path:
    if isinstance(config, IntelligenceConfig):
        return config.core.index_dir
    return config.index_dir


def collection_vector_index_dir(
    config: Config | IntelligenceConfig,
    collection_id: str,
) -> Path:
    """Return the collection-isolated filesystem directory for a collection's indexes."""
    if not isinstance(collection_id, str) or not collection_id.strip():
        raise ValueError("collection_id must be a nonblank string")
    digest = hashlib.sha256(collection_id.encode("utf-8")).hexdigest()
    return _resolve_index_root(config) / digest


def compute_corpus_fingerprint(reader: CollectionReader) -> str:
    """Compute a deterministic streaming SHA-256 fingerprint over all chunks in a collection."""
    hasher = hashlib.sha256()
    chunk_count = 0
    for chunk in reader.iter_chunks():
        if chunk.collection_id != reader.collection_id:
            raise ValueError(
                f"Reader chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, "
                f"expected {reader.collection_id!r}"
            )
        chunk_count += 1
        line = (
            f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
            f"{chunk.chunk_index}\t{_sha256_text(chunk.text)}\n"
        )
        hasher.update(line.encode("utf-8"))
    if chunk_count == 0:
        return f"empty:{hasher.hexdigest()}"
    return hasher.hexdigest()


def _batched(iterable: Iterable[ChunkRecord], size: int) -> Iterator[list[ChunkRecord]]:
    iterator = iter(iterable)
    while batch := list(islice(iterator, size)):
        yield batch


class _BoundedPageCache:
    """Bounded LRU lookup for source PageRecord metadata during chunk indexing."""

    def __init__(self, reader: CollectionReader, capacity: int = _PAGE_CACHE_CAPACITY) -> None:
        self._reader = reader
        self._capacity = max(1, capacity)
        self._cache: OrderedDict[tuple[str, int], PageRecord | None] = OrderedDict()

    def get(self, document_id: str, page_number: int) -> PageRecord | None:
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

        self._cache[key] = page
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        return page


def _collect_partial_pages(reader: CollectionReader) -> set[tuple[str, int]]:
    partial: set[tuple[str, int]] = set()
    for err in reader.iter_errors():
        if err.collection_id != reader.collection_id:
            raise ValueError(
                f"ProcessingError {err.error_id} belongs to {err.collection_id!r}, "
                f"expected {reader.collection_id!r}"
            )
        if err.document_id is not None and err.page_number is not None and err.stage != "ingestion":
            partial.add((err.document_id, err.page_number))
    return partial


def _row_to_chunk_metadata(row: tuple[object, ...]) -> VectorChunkMetadata:
    return VectorChunkMetadata(
        position=int(row[0]),  # type: ignore[arg-type]
        collection_id=str(row[1]),
        document_id=str(row[2]),
        page_number=int(row[3]),  # type: ignore[arg-type]
        chunk_id=str(row[4]),
        chunk_index=int(row[5]),  # type: ignore[arg-type]
        source_type=row[6],  # type: ignore[arg-type]
        extraction_method=row[7],  # type: ignore[arg-type]
        is_partial_page=bool(row[8]),
        page_status=row[9],  # type: ignore[arg-type]
        text=str(row[10]),
        text_hash=str(row[11]),
    )


def _insert_metadata_rows(
    conn: sqlite3.Connection,
    rows: list[tuple[object, ...]],
) -> None:
    if not rows:
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.executemany(
            """
            INSERT INTO chunk_metadata (
                position, collection_id, document_id, page_number, chunk_id, chunk_index,
                source_type, extraction_method, is_partial_page, page_status, text, text_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _verify_sqlite_metadata_file(
    meta_path: Path,
    *,
    collection_id: str,
    expected_count: int,
) -> tuple[sqlite3.Connection, int]:
    """Validate SQLite chunk_metadata invariants without loading all rows into Python objects."""
    try:
        conn = _connect_sqlite(meta_path, read_only=True)
    except sqlite3.Error as exc:
        raise CorruptVectorIndexError(
            f"Cannot open metadata database {meta_path} for {collection_id!r}: {exc}"
        ) from exc

    try:
        stats = conn.execute(
            "SELECT COUNT(*), MIN(position), MAX(position) FROM chunk_metadata"
        ).fetchone()
        assert stats is not None
        actual_count = int(stats[0])
        if actual_count != expected_count:
            raise CorruptVectorIndexError(
                f"Metadata row count ({actual_count}) disagrees with manifest unit_count ({expected_count})."
            )
        if actual_count > 0:
            min_pos, max_pos = int(stats[1]), int(stats[2])
            if min_pos != 0 or max_pos != actual_count - 1:
                raise CorruptVectorIndexError(
                    f"Contiguous 0-based position mapping violated: min={min_pos}, max={max_pos}, count={actual_count}."
                )
        bad_col = conn.execute(
            "SELECT collection_id, chunk_id FROM chunk_metadata WHERE collection_id != ? LIMIT 1",
            (collection_id,),
        ).fetchone()
        if bad_col is not None:
            raise CorruptVectorIndexError(
                f"Cross-collection chunk {bad_col[1]} ({bad_col[0]!r}) in index."
            )
        return conn, actual_count
    except CorruptVectorIndexError:
        conn.close()
        raise
    except sqlite3.Error as exc:
        conn.close()
        raise CorruptVectorIndexError(f"Corrupt metadata database {meta_path}: {exc}") from exc


def _verify_generation_dir(
    gen_dir: Path,
    *,
    collection_id: str,
    expected_embedding_model: str | None = None,
    expected_dimension: int | None = None,
) -> tuple[VectorIndexManifest, faiss.IndexFlatIP | None, sqlite3.Connection]:
    """Validate manifest, checksums, FAISS index, and SQLite metadata in a generation directory."""
    manifest_path = gen_dir / _MANIFEST_FILENAME
    meta_path = gen_dir / _META_DB_FILENAME
    faiss_path = gen_dir / _FAISS_FILENAME

    if not manifest_path.is_file():
        raise CorruptVectorIndexError(f"Missing generation manifest at {manifest_path}.")

    try:
        manifest = VectorIndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
        raise CorruptVectorIndexError(
            f"Corrupt vector index manifest for collection {collection_id!r}: {exc}"
        ) from exc

    if manifest.format_version != VECTOR_INDEX_FORMAT_VERSION:
        raise VectorIndexCompatibilityError(
            f"Unsupported vector index format_version {manifest.format_version}; "
            f"expected {VECTOR_INDEX_FORMAT_VERSION}."
        )
    if manifest.collection_id != collection_id:
        raise VectorIndexCompatibilityError(
            f"Index manifest belongs to collection {manifest.collection_id!r}, "
            f"cannot load for {collection_id!r}."
        )
    if manifest.metadata_format != "sqlite":
        raise CorruptVectorIndexError(
            f"Generation manifest has unexpected metadata_format {manifest.metadata_format!r}."
        )
    if expected_embedding_model is not None and manifest.embedding_model != expected_embedding_model.strip():
        raise VectorIndexCompatibilityError(
            f"Embedding model mismatch: persisted index uses {manifest.embedding_model!r}, "
            f"configured model is {expected_embedding_model.strip()!r}."
        )
    if expected_dimension is not None and manifest.dimension > 0 and manifest.dimension != expected_dimension:
        raise VectorIndexCompatibilityError(
            f"Embedding dimension mismatch: persisted index has dimension {manifest.dimension}, "
            f"configured dimension is {expected_dimension}."
        )

    if not meta_path.is_file():
        raise CorruptVectorIndexError(f"Incomplete generation: missing metadata database {meta_path}.")
    if _sha256_file(meta_path) != manifest.metadata_sha256:
        raise CorruptVectorIndexError(
            f"Metadata checksum mismatch for collection {collection_id!r}; generation may be corrupt."
        )

    faiss_index: faiss.IndexFlatIP | None = None
    if manifest.unit_count > 0:
        if not faiss_path.is_file():
            raise CorruptVectorIndexError(f"Incomplete generation: missing FAISS file {faiss_path}.")
        if _sha256_file(faiss_path) != manifest.faiss_sha256:
            raise CorruptVectorIndexError(
                f"FAISS checksum mismatch for collection {collection_id!r}; generation may be corrupt."
            )
        try:
            raw_index = faiss.read_index(str(faiss_path))
        except Exception as exc:
            raise CorruptVectorIndexError(f"Failed to deserialize FAISS index {faiss_path}: {exc}") from exc
        if not isinstance(raw_index, faiss.IndexFlatIP):
            raise CorruptVectorIndexError(
                f"Unexpected FAISS index type {type(raw_index).__name__}; expected IndexFlatIP."
            )
        if int(raw_index.d) != manifest.dimension:
            raise CorruptVectorIndexError(
                f"FAISS index dimension ({raw_index.d}) disagrees with manifest ({manifest.dimension})."
            )
        if int(raw_index.ntotal) != manifest.unit_count:
            raise CorruptVectorIndexError(
                f"FAISS vector count ({raw_index.ntotal}) disagrees with manifest ({manifest.unit_count})."
            )
        faiss_index = raw_index

    meta_conn, _ = _verify_sqlite_metadata_file(
        meta_path,
        collection_id=collection_id,
        expected_count=manifest.unit_count,
    )
    return manifest, faiss_index, meta_conn


class VectorCollectionIndex:
    """Persistent exact-cosine FAISS IndexFlatIP store scoped to one collection."""

    def __init__(
        self,
        *,
        collection_id: str,
        embedding_model: str,
        dimension: int,
        index_dir: Path,
        corpus_fingerprint: str = "empty:0",
        created_at: str | None = None,
        updated_at: str | None = None,
        faiss_index: faiss.IndexFlatIP | None = None,
        unit_count: int = 0,
        active_generation: str | None = None,
        generation_seq: int = 0,
        meta_conn: sqlite3.Connection | None = None,
        meta_db_path: Path | None = None,
        readonly_committed: bool = False,
        temp_work_dir: str | None = None,
        reader_lease: tuple[int, int] | None = None,
        expected_active_generation: str | None = None,
    ) -> None:
        if not isinstance(collection_id, str) or not collection_id.strip():
            raise ValueError("collection_id must be a nonblank string")
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise ValueError("embedding_model must be a nonblank string")
        if type(dimension) is not int or dimension < 0:
            raise ValueError("dimension must be a non-negative integer")

        self._collection_id = collection_id
        self._embedding_model = embedding_model.strip()
        self._dimension = dimension
        self._index_dir = index_dir
        self._corpus_fingerprint = corpus_fingerprint
        now = _utc_now()
        self._created_at = created_at or now
        self._updated_at = updated_at or now
        self._faiss_index: faiss.IndexFlatIP | None = (
            faiss_index
            if faiss_index is not None
            else (faiss.IndexFlatIP(dimension) if dimension > 0 else None)
        )
        self._unit_count = unit_count
        self._active_generation = active_generation
        self._expected_active_generation = (
            expected_active_generation
            if expected_active_generation is not None
            else active_generation
        )
        self._generation_seq = generation_seq
        self._meta_db_path = meta_db_path
        self._readonly_committed = readonly_committed
        self._temp_work_dir = temp_work_dir
        self._conn_holder: list[sqlite3.Connection | None] = [meta_conn]
        self._lease_holder: list[tuple[int, int] | None] = [reader_lease]
        self._finalizer = weakref.finalize(
            self,
            _finalize_cleanup,
            self._conn_holder,
            self._temp_work_dir,
            self._lease_holder,
        )
        self._needs_fingerprint_recompute = False

    @classmethod
    def create_empty(
        cls,
        config: Config | IntelligenceConfig,
        collection_id: str,
        *,
        embedding_model: str | None = None,
        dimension: int | None = None,
    ) -> VectorCollectionIndex:
        """Create a new empty collection-scoped FAISS vector index ready for batched additions."""
        resolved_model = (
            embedding_model
            if embedding_model is not None
            else (
                config.embedding_model
                if isinstance(config, IntelligenceConfig)
                else "text-embedding-3-small"
            )
        )
        configured_dim = (
            dimension
            if dimension is not None
            else (config.embedding_dimensions if isinstance(config, IntelligenceConfig) else None)
        )
        resolved_dim = resolve_embedding_dimension(resolved_model, configured_dim)
        return cls(
            collection_id=collection_id,
            embedding_model=resolved_model,
            dimension=(resolved_dim if resolved_dim is not None else 0),
            index_dir=collection_vector_index_dir(config, collection_id),
            corpus_fingerprint=f"empty:{hashlib.sha256(b'').hexdigest()}",
        )

    def close(self) -> None:
        """Release any open SQLite metadata connection and temporary staging directory."""
        self._finalizer()

    def __enter__(self) -> VectorCollectionIndex:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def collection_id(self) -> str:
        return self._collection_id

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def unit_count(self) -> int:
        return self._unit_count

    @property
    def index_dir(self) -> Path:
        return self._index_dir

    @property
    def corpus_fingerprint(self) -> str:
        return self._corpus_fingerprint

    @property
    def created_at(self) -> str:
        return self._created_at

    @property
    def updated_at(self) -> str:
        return self._updated_at

    @property
    def active_generation(self) -> str | None:
        return self._active_generation

    def _ensure_meta_conn(self, *, writable: bool) -> sqlite3.Connection:
        existing_conn = self._conn_holder[0]
        if not writable and existing_conn is not None:
            return existing_conn

        if existing_conn is None and self._meta_db_path is None:
            temp_dir = tempfile.mkdtemp(prefix="ledis_vec_meta_")
            work_path = Path(temp_dir) / _META_DB_FILENAME
            conn = _init_metadata_db(work_path)
            self._replace_working_state(conn, work_path, temp_dir, readonly=False)
            return conn

        if writable and self._readonly_committed:
            assert existing_conn is not None
            temp_dir = tempfile.mkdtemp(prefix="ledis_vec_cow_")
            work_path = Path(temp_dir) / _META_DB_FILENAME
            cloned = _copy_sqlite_db(existing_conn, work_path)
            self._replace_working_state(cloned, work_path, temp_dir, readonly=False)
            return cloned

        assert existing_conn is not None
        return existing_conn

    def _replace_working_state(
        self,
        new_conn: sqlite3.Connection | None,
        new_db_path: Path | None,
        new_temp_dir: str | None,
        *,
        readonly: bool,
        reader_lease: tuple[int, int] | None = None,
    ) -> None:
        old_conn = self._conn_holder[0]
        old_lease = self._lease_holder[0]
        old_temp = self._temp_work_dir
        self._finalizer.detach()
        if old_conn is not None:
            try:
                old_conn.close()
            except sqlite3.Error:
                pass
        if old_lease is not None:
            _release_reader_lease(old_lease)
        if old_temp is not None:
            shutil.rmtree(old_temp, ignore_errors=True)
        self._conn_holder = [new_conn]
        self._lease_holder = [reader_lease]
        self._meta_db_path = new_db_path
        self._temp_work_dir = new_temp_dir
        self._readonly_committed = readonly
        self._finalizer = weakref.finalize(
            self,
            _finalize_cleanup,
            self._conn_holder,
            self._temp_work_dir,
            self._lease_holder,
        )

    def has_chunk(self, chunk_id: str) -> bool:
        if self._unit_count == 0 or (self._conn_holder[0] is None and self._meta_db_path is None):
            return False
        conn = self._ensure_meta_conn(writable=False)
        row = conn.execute("SELECT 1 FROM chunk_metadata WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return row is not None

    def _lookup_chunk_signature(self, chunk_id: str) -> tuple[str, str, int, int] | None:
        if self._unit_count == 0 or (self._conn_holder[0] is None and self._meta_db_path is None):
            return None
        conn = self._ensure_meta_conn(writable=False)
        row = conn.execute(
            "SELECT text_hash, document_id, page_number, chunk_index FROM chunk_metadata WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        return str(row[0]), str(row[1]), int(row[2]), int(row[3])

    def _read_metadata_batch(self, positions: list[int]) -> dict[int, VectorChunkMetadata]:
        if not positions or (self._conn_holder[0] is None and self._meta_db_path is None):
            return {}
        conn = self._ensure_meta_conn(writable=False)
        placeholders = ",".join("?" for _ in positions)
        rows = conn.execute(
            f"""
            SELECT position, collection_id, document_id, page_number, chunk_id, chunk_index,
                   source_type, extraction_method, is_partial_page, page_status, text, text_hash
            FROM chunk_metadata
            WHERE position IN ({placeholders})
            """,
            tuple(positions),
        ).fetchall()
        result: dict[int, VectorChunkMetadata] = {}
        for row in rows:
            try:
                meta = _row_to_chunk_metadata(row)
            except (ValidationError, ValueError, TypeError) as exc:
                raise CorruptVectorIndexError(f"Corrupt metadata row for position {row[0]}: {exc}") from exc
            result[meta.position] = meta
        return result

    def add_embeddings(
        self,
        chunks: Sequence[ChunkRecord],
        vectors: np.ndarray | Sequence[Sequence[float]],
        *,
        page_statuses: Mapping[tuple[str, int], Literal["processed", "failed", "missing"]] | None = None,
        extraction_methods: Mapping[tuple[str, int], str | None] | None = None,
        partial_pages: set[tuple[str, int]] | frozenset[tuple[str, int]] | None = None,
        source_type: Literal["chunk", "table"] = "chunk",
    ) -> AddEmbeddingsResult:
        """Validate, normalize, deduplicate, and append chunk embeddings using disk-backed metadata."""
        if len(chunks) == 0:
            vec_arr = np.asarray(vectors)
            if vec_arr.ndim >= 1 and vec_arr.shape[0] != 0:
                raise ValueError("Vector count does not match empty chunk batch.")
            return AddEmbeddingsResult(added=0, skipped_duplicates=0)

        normalized_vectors = normalize_embeddings(vectors)
        if normalized_vectors.ndim != 2 or normalized_vectors.shape[0] != len(chunks):
            raise ValueError(
                f"Vector count ({normalized_vectors.shape[0]}) must match chunk count ({len(chunks)})."
            )
        batch_dim = int(normalized_vectors.shape[1])

        if self._dimension == 0:
            self._dimension = batch_dim
            self._faiss_index = faiss.IndexFlatIP(batch_dim)
        elif batch_dim != self._dimension:
            raise VectorIndexCompatibilityError(
                f"Vector dimension {batch_dim} does not match index dimension {self._dimension}."
            )
        elif self._faiss_index is None:
            self._faiss_index = faiss.IndexFlatIP(self._dimension)

        conn = self._ensure_meta_conn(writable=True)
        keep_rows: list[int] = []
        db_rows: list[tuple[object, ...]] = []
        fp_lines: list[str] = []
        skipped_duplicates = 0
        batch_seen: dict[str, tuple[str, str, int, int]] = {}
        next_pos = self._unit_count

        for row_idx, chunk in enumerate(chunks):
            if chunk.collection_id != self._collection_id:
                raise ValueError(
                    f"Chunk {chunk.chunk_id} belongs to collection {chunk.collection_id!r}, "
                    f"expected {self._collection_id!r}."
                )
            t_hash = _sha256_text(chunk.text)
            incoming_sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)

            existing_sig = batch_seen.get(chunk.chunk_id)
            if existing_sig is None:
                row = conn.execute(
                    "SELECT text_hash, document_id, page_number, chunk_index FROM chunk_metadata WHERE chunk_id = ?",
                    (chunk.chunk_id,),
                ).fetchone()
                if row is not None:
                    existing_sig = (str(row[0]), str(row[1]), int(row[2]), int(row[3]))

            if existing_sig is not None:
                if existing_sig == incoming_sig:
                    skipped_duplicates += 1
                    continue
                raise VectorIndexConflictError(
                    f"Conflicting duplicate chunk_id {chunk.chunk_id!r} for collection {self._collection_id!r}; "
                    f"rebuild the index to replace modified chunks."
                )

            batch_seen[chunk.chunk_id] = incoming_sig
            page_key = (chunk.document_id, chunk.page_number)
            page_status = page_statuses.get(page_key, "processed") if page_statuses is not None else "processed"
            ext_method = extraction_methods.get(page_key) if extraction_methods is not None else None
            is_partial = page_key in partial_pages if partial_pages is not None else False

            db_rows.append(
                (
                    next_pos,
                    chunk.collection_id,
                    chunk.document_id,
                    chunk.page_number,
                    chunk.chunk_id,
                    chunk.chunk_index,
                    source_type,
                    ext_method,
                    int(is_partial),
                    page_status,
                    chunk.text,
                    t_hash,
                )
            )
            fp_lines.append(
                f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                f"{chunk.chunk_index}\t{t_hash}\n"
            )
            keep_rows.append(row_idx)
            next_pos += 1

        if not keep_rows:
            return AddEmbeddingsResult(added=0, skipped_duplicates=skipped_duplicates)

        selected_vectors = np.ascontiguousarray(normalized_vectors[keep_rows], dtype=np.float32)
        _insert_metadata_rows(conn, db_rows)
        self._faiss_index.add(selected_vectors)
        self._unit_count = next_pos
        self._needs_fingerprint_recompute = True
        self._updated_at = _utc_now()

        return AddEmbeddingsResult(added=len(keep_rows), skipped_duplicates=skipped_duplicates)

    def _query_filtered_positions(self, filters: RetrievalFilter) -> list[int]:
        if self._unit_count == 0 or (self._conn_holder[0] is None and self._meta_db_path is None):
            return []
        conn = self._ensure_meta_conn(writable=False)
        clauses: list[str] = []
        params: list[object] = []

        if filters.document_ids is not None:
            placeholders = ",".join("?" for _ in filters.document_ids)
            clauses.append(f"document_id IN ({placeholders})")
            params.extend(filters.document_ids)
        if filters.min_page is not None:
            clauses.append("page_number >= ?")
            params.append(filters.min_page)
        if filters.max_page is not None:
            clauses.append("page_number <= ?")
            params.append(filters.max_page)
        if filters.source_types is not None:
            placeholders = ",".join("?" for _ in filters.source_types)
            clauses.append(f"source_type IN ({placeholders})")
            params.extend(filters.source_types)
        if filters.extraction_methods is not None:
            placeholders = ",".join("?" for _ in filters.extraction_methods)
            clauses.append(f"extraction_method IN ({placeholders})")
            params.extend(filters.extraction_methods)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT position FROM chunk_metadata {where_sql} ORDER BY position"
        return [int(row[0]) for row in conn.execute(sql, tuple(params)).fetchall()]

    def search(
        self,
        query_vector: np.ndarray | Sequence[float],
        *,
        top_k: int = 8,
        filters: RetrievalFilter | None = None,
    ) -> tuple[VectorSearchHit, ...]:
        """Search exact cosine similarity over indexed chunks with SQLite-backed filtering."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        normalized_query = normalize_embeddings(query_vector)
        if normalized_query.ndim == 2:
            if normalized_query.shape[0] != 1:
                raise ValueError("search() expects a single query vector.")
            q_vec = normalized_query
        else:
            q_vec = np.ascontiguousarray(normalized_query.reshape(1, -1), dtype=np.float32)

        q_dim = int(q_vec.shape[1])
        if self._dimension > 0 and q_dim != self._dimension:
            raise VectorIndexCompatibilityError(
                f"Query vector dimension {q_dim} does not match index dimension {self._dimension}."
            )

        if self._unit_count == 0 or self._faiss_index is None or self._faiss_index.ntotal == 0:
            return ()

        if filters is not None:
            matching_positions = self._query_filtered_positions(filters)
            if not matching_positions:
                return ()
            k = min(top_k, len(matching_positions))
            selector = faiss.IDSelectorBatch(matching_positions)
            params = faiss.SearchParameters(sel=selector)
            scores, ids = self._faiss_index.search(q_vec, k, params=params)
        else:
            k = min(top_k, self._unit_count)
            scores, ids = self._faiss_index.search(q_vec, k)

        positions = [int(raw_pos) for raw_pos in ids[0] if int(raw_pos) >= 0]
        if not positions:
            return ()
        meta_map = self._read_metadata_batch(positions)

        hits: list[VectorSearchHit] = []
        for rank_idx, (raw_score, raw_pos) in enumerate(zip(scores[0], ids[0]), start=1):
            pos = int(raw_pos)
            if pos < 0:
                continue
            meta = meta_map.get(pos)
            if meta is None:
                raise CorruptVectorIndexError(
                    f"Metadata missing for FAISS position {pos} in collection {self._collection_id!r}."
                )
            if meta.collection_id != self._collection_id:
                raise CorruptVectorIndexError(
                    f"Cross-collection metadata detected at position {pos}: "
                    f"found {meta.collection_id!r}, expected {self._collection_id!r}."
                )
            clamped_score = float(max(-1.0, min(1.0, float(raw_score))))
            hits.append(meta.to_search_hit(score=clamped_score, rank=rank_idx))
        return tuple(hits)

    @classmethod
    def _allocate_generation(cls, index_dir: Path) -> tuple[str, int]:
        max_seq = 0
        active_path = index_dir / _ACTIVE_POINTER_FILENAME
        if active_path.is_file():
            try:
                pointer = ActiveGenerationPointer.model_validate_json(active_path.read_text(encoding="utf-8"))
                max_seq = max(max_seq, pointer.generation_seq)
            except (OSError, UnicodeDecodeError, ValidationError, ValueError):
                pass
        gens_dir = index_dir / _GENERATIONS_DIRNAME
        if gens_dir.is_dir():
            for child in gens_dir.iterdir():
                match = _GEN_SEQ_PATTERN.match(child.name)
                if match:
                    max_seq = max(max_seq, int(match.group(1)))
        next_seq = max_seq + 1
        return f"gen_{next_seq:06d}_{uuid4().hex[:8]}", next_seq

    @classmethod
    def _stage_metadata_db(cls, src_conn: sqlite3.Connection | None, staging_dir: Path) -> Path:
        dst_path = staging_dir / _META_DB_FILENAME
        if src_conn is not None:
            dst_conn = _copy_sqlite_db(src_conn, dst_path)
            dst_conn.close()
        else:
            dst_conn = _init_metadata_db(dst_path)
            dst_conn.close()
        _fsync_file(dst_path)
        return dst_path

    @classmethod
    def _stage_faiss_index(
        cls,
        faiss_index: faiss.IndexFlatIP | None,
        staging_dir: Path,
        *,
        unit_count: int,
    ) -> str | None:
        if unit_count == 0:
            return None
        if faiss_index is None or int(faiss_index.ntotal) != unit_count:
            raise CorruptVectorIndexError(
                f"FAISS vector count mismatch during staging: index has "
                f"{faiss_index.ntotal if faiss_index else 0}, expected {unit_count}."
            )
        faiss_path = staging_dir / _FAISS_FILENAME
        faiss.write_index(faiss_index, str(faiss_path))
        _fsync_file(faiss_path)
        return _sha256_file(faiss_path)

    @classmethod
    def _write_and_validate_manifest(
        cls,
        staging_dir: Path,
        *,
        collection_id: str,
        embedding_model: str,
        dimension: int,
        unit_count: int,
        corpus_fingerprint: str,
        created_at: str,
        updated_at: str,
        generation_id: str,
        metadata_sha256: str,
        faiss_sha256: str | None,
    ) -> VectorIndexManifest:
        manifest = VectorIndexManifest(
            format_version=VECTOR_INDEX_FORMAT_VERSION,
            collection_id=collection_id,
            embedding_model=embedding_model,
            dimension=dimension,
            unit_count=unit_count,
            corpus_fingerprint=corpus_fingerprint,
            created_at=created_at,
            updated_at=updated_at,
            metadata_sha256=metadata_sha256,
            faiss_sha256=faiss_sha256,
            generation_id=generation_id,
            metadata_format="sqlite",
        )
        manifest_path = staging_dir / _MANIFEST_FILENAME
        _write_and_fsync_text(manifest_path, manifest.model_dump_json(indent=2))
        _fsync_dir(staging_dir)

        # Pre-activation full integrity verification before touching active pointer.
        _, _, check_conn = _verify_generation_dir(
            staging_dir,
            collection_id=collection_id,
            expected_embedding_model=embedding_model,
            expected_dimension=(dimension if dimension > 0 else None),
        )
        check_conn.close()
        return manifest

    @classmethod
    def _read_active_pointer(
        cls,
        index_dir: Path,
        *,
        expected_collection_id: str,
    ) -> ActiveGenerationPointer:
        active_path = index_dir / _ACTIVE_POINTER_FILENAME
        try:
            pointer = ActiveGenerationPointer.model_validate_json(active_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
            raise CorruptVectorIndexError(
                f"Corrupt active generation pointer for collection {expected_collection_id!r}: {exc}"
            ) from exc
        if pointer.pointer_version != VECTOR_ACTIVE_POINTER_VERSION:
            raise VectorIndexCompatibilityError(
                f"Unsupported active pointer_version {pointer.pointer_version}."
            )
        if pointer.collection_id != expected_collection_id:
            raise VectorIndexCompatibilityError(
                f"Active pointer belongs to collection {pointer.collection_id!r}, "
                f"cannot load for {expected_collection_id!r}."
            )
        return pointer

    @classmethod
    def _commit_active_pointer(cls, index_dir: Path, pointer: ActiveGenerationPointer) -> None:
        active_path = index_dir / _ACTIVE_POINTER_FILENAME
        tmp_active = index_dir / f"{_ACTIVE_POINTER_FILENAME}.tmp.{os.getpid()}.{uuid4().hex[:8]}"
        try:
            _write_and_fsync_text(tmp_active, pointer.model_dump_json(indent=2))
            os.replace(tmp_active, active_path)
            _fsync_dir(index_dir)
        finally:
            if tmp_active.exists():
                try:
                    tmp_active.unlink()
                except OSError:
                    pass

    @classmethod
    def _cleanup_obsolete_generations(
        cls,
        index_dir: Path,
        *,
        active_generation: str,
        remove_legacy_root_files: bool = False,
    ) -> None:
        protected: set[str] = {active_generation}
        active_path = index_dir / _ACTIVE_POINTER_FILENAME
        if active_path.is_file():
            try:
                current_pointer = ActiveGenerationPointer.model_validate_json(
                    active_path.read_text(encoding="utf-8")
                )
                protected.add(current_pointer.active_generation)
            except (OSError, UnicodeDecodeError, ValidationError, ValueError):
                pass

        gens_dir = index_dir / _GENERATIONS_DIRNAME
        removed_any = False
        if gens_dir.is_dir():
            for child in gens_dir.iterdir():
                if child.name in protected:
                    continue
                if child.is_dir():
                    if _has_active_reader(child):
                        logger.info(
                            "Deferring cleanup of generation %s because an active reader lease exists.",
                            child.name,
                        )
                        continue
                    shutil.rmtree(child)
                    removed_any = True
                else:
                    child.unlink()
                    removed_any = True
        if removed_any:
            _fsync_dir(gens_dir)

        if remove_legacy_root_files:
            for legacy_name in (_LEGACY_META_FILENAME, _FAISS_FILENAME, _MANIFEST_FILENAME):
                legacy_path = index_dir / legacy_name
                if legacy_path.is_file():
                    legacy_path.unlink()
            _fsync_dir(index_dir)

    def _commit_staged_generation(
        self,
        staging_dir: Path,
        *,
        gen_id: str,
        gen_seq: int,
        manifest: VectorIndexManifest,
        faiss_index: faiss.IndexFlatIP | None,
        remove_legacy_root_files: bool = False,
    ) -> Path:
        gens_dir = self._index_dir / _GENERATIONS_DIRNAME
        gens_dir.mkdir(parents=True, exist_ok=True)
        final_gen_dir = gens_dir / gen_id

        # Close any handle to staging DB cleanly on caller before atomic directory rename.
        if self._conn_holder[0] is not None and self._meta_db_path == staging_dir / _META_DB_FILENAME:
            self._conn_holder[0].close()
            self._conn_holder[0] = None

        _fsync_dir(staging_dir)
        os.replace(staging_dir, final_gen_dir)
        _fsync_dir(gens_dir)

        pointer = ActiveGenerationPointer(
            pointer_version=VECTOR_ACTIVE_POINTER_VERSION,
            collection_id=self._collection_id,
            active_generation=gen_id,
            generation_seq=gen_seq,
            format_version=VECTOR_INDEX_FORMAT_VERSION,
            committed_at=_utc_now(),
        )
        self._commit_active_pointer(self._index_dir, pointer)

        # Re-read the active pointer while holding the writer lock before cleanup.
        verified_pointer = self._read_active_pointer(
            self._index_dir,
            expected_collection_id=self._collection_id,
        )

        final_meta_path = final_gen_dir / _META_DB_FILENAME
        new_lease = _try_acquire_reader_lease(final_gen_dir)
        try:
            ro_conn = _connect_sqlite(final_meta_path, read_only=True)
        except Exception:
            _release_reader_lease(new_lease)
            raise
        self._replace_working_state(
            ro_conn,
            final_meta_path,
            None,
            readonly=True,
            reader_lease=new_lease,
        )
        self._active_generation = gen_id
        self._expected_active_generation = gen_id
        self._generation_seq = gen_seq
        self._faiss_index = faiss_index
        self._unit_count = manifest.unit_count
        self._corpus_fingerprint = manifest.corpus_fingerprint
        self._created_at = manifest.created_at
        self._updated_at = manifest.updated_at

        try:
            self._cleanup_obsolete_generations(
                self._index_dir,
                active_generation=verified_pointer.active_generation,
                remove_legacy_root_files=remove_legacy_root_files,
            )
        except Exception as exc:
            logger.warning(
                "Post-commit cleanup failed for collection %r active generation %r: %s",
                self._collection_id,
                verified_pointer.active_generation,
                exc,
            )

        return self._index_dir

    def _verify_expected_base_generation_locked(self) -> None:
        """Reject save() if another writer committed since this instance was created or loaded."""
        active_path = self._index_dir / _ACTIVE_POINTER_FILENAME
        legacy_manifest_path = self._index_dir / _MANIFEST_FILENAME

        if self._expected_active_generation is None:
            if active_path.is_file():
                current = self._read_active_pointer(
                    self._index_dir,
                    expected_collection_id=self._collection_id,
                )
                raise StaleVectorIndexWriteError(
                    f"Cannot commit newly created index for collection {self._collection_id!r}: "
                    f"active generation {current.active_generation!r} already exists on disk."
                )
            if legacy_manifest_path.is_file():
                raise StaleVectorIndexWriteError(
                    f"Cannot commit newly created index for collection {self._collection_id!r}: "
                    f"legacy index manifest already exists on disk."
                )
            return

        if not active_path.is_file():
            raise StaleVectorIndexWriteError(
                f"Cannot commit save for collection {self._collection_id!r}: expected base generation "
                f"{self._expected_active_generation!r}, but active pointer is missing."
            )
        current = self._read_active_pointer(
            self._index_dir,
            expected_collection_id=self._collection_id,
        )
        if current.active_generation != self._expected_active_generation:
            raise StaleVectorIndexWriteError(
                f"Stale write rejected for collection {self._collection_id!r}: instance was loaded "
                f"from generation {self._expected_active_generation!r}, but active generation on disk "
                f"is now {current.active_generation!r}."
            )

    def save(self) -> Path:
        """Persist current index into a new verified generation and commit active.json under writer lock."""
        with _collection_writer_lock(self._index_dir):
            return self._save_locked()

    def _save_locked(self) -> Path:
        self._verify_expected_base_generation_locked()
        gens_dir = self._index_dir / _GENERATIONS_DIRNAME
        gens_dir.mkdir(parents=True, exist_ok=True)
        gen_id, gen_seq = self._allocate_generation(self._index_dir)
        staging_dir = gens_dir / f".staging_{os.getpid()}_{uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            src_conn = (
                self._ensure_meta_conn(writable=False)
                if (self._conn_holder[0] is not None or self._meta_db_path is not None)
                else None
            )
            if self._needs_fingerprint_recompute and src_conn is not None:
                fp_hasher = hashlib.sha256()
                for row in src_conn.execute(
                    "SELECT chunk_id, document_id, page_number, chunk_index, text_hash FROM chunk_metadata ORDER BY position"
                ):
                    fp_hasher.update(f"{row[0]}\t{row[1]}\t{row[2]}\t{row[3]}\t{row[4]}\n".encode("utf-8"))
                self._corpus_fingerprint = (
                    f"empty:{fp_hasher.hexdigest()}" if self._unit_count == 0 else fp_hasher.hexdigest()
                )
                self._needs_fingerprint_recompute = False
            staged_meta_path = self._stage_metadata_db(src_conn, staging_dir)
            metadata_sha = _sha256_file(staged_meta_path)
            faiss_sha = self._stage_faiss_index(
                self._faiss_index,
                staging_dir,
                unit_count=self._unit_count,
            )
            manifest = self._write_and_validate_manifest(
                staging_dir,
                collection_id=self._collection_id,
                embedding_model=self._embedding_model,
                dimension=self._dimension,
                unit_count=self._unit_count,
                corpus_fingerprint=self._corpus_fingerprint,
                created_at=self._created_at,
                updated_at=self._updated_at,
                generation_id=gen_id,
                metadata_sha256=metadata_sha,
                faiss_sha256=faiss_sha,
            )
            return self._commit_staged_generation(
                staging_dir,
                gen_id=gen_id,
                gen_seq=gen_seq,
                manifest=manifest,
                faiss_index=(self._faiss_index if self._unit_count > 0 else None),
            )
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    @classmethod
    def exists(cls, config: Config | IntelligenceConfig, collection_id: str) -> bool:
        index_dir = collection_vector_index_dir(config, collection_id)
        return (
            (index_dir / _ACTIVE_POINTER_FILENAME).is_file()
            or (index_dir / _MANIFEST_FILENAME).is_file()
        )

    @classmethod
    def _migrate_legacy_v1_index(
        cls,
        config: Config | IntelligenceConfig,
        index_dir: Path,
        collection_id: str,
        *,
        expected_embedding_model: str | None,
        expected_dimension: int | None,
        writer_locked: bool = False,
    ) -> VectorCollectionIndex:
        """Safely validate and migrate legacy B2.1 v1 index under writer lock without losing old files."""
        if not writer_locked:
            with _collection_writer_lock(index_dir):
                return cls._migrate_legacy_v1_index(
                    config,
                    index_dir,
                    collection_id,
                    expected_embedding_model=expected_embedding_model,
                    expected_dimension=expected_dimension,
                    writer_locked=True,
                )

        # Another writer may have completed migration while we waited for .writer.lock.
        if (index_dir / _ACTIVE_POINTER_FILENAME).is_file():
            return cls._load_committed_v2(
                index_dir,
                collection_id,
                expected_embedding_model=expected_embedding_model,
                expected_dimension=expected_dimension,
            )

        manifest_path = index_dir / _MANIFEST_FILENAME
        legacy_meta_path = index_dir / _LEGACY_META_FILENAME
        legacy_faiss_path = index_dir / _FAISS_FILENAME

        try:
            manifest = VectorIndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
            raise CorruptVectorIndexError(
                f"Corrupt legacy vector index manifest for collection {collection_id!r}: {exc}"
            ) from exc

        if manifest.format_version != LEGACY_VECTOR_INDEX_FORMAT_VERSION:
            raise VectorIndexCompatibilityError(
                f"Unsupported legacy vector index format_version {manifest.format_version}; "
                f"expected {LEGACY_VECTOR_INDEX_FORMAT_VERSION} or {VECTOR_INDEX_FORMAT_VERSION}."
            )
        if manifest.collection_id != collection_id:
            raise VectorIndexCompatibilityError(
                f"Index manifest belongs to collection {manifest.collection_id!r}, "
                f"cannot load for {collection_id!r}."
            )
        if expected_embedding_model is not None and manifest.embedding_model != expected_embedding_model.strip():
            raise VectorIndexCompatibilityError(
                f"Embedding model mismatch: persisted index uses {manifest.embedding_model!r}, "
                f"configured model is {expected_embedding_model.strip()!r}."
            )
        if expected_dimension is not None and manifest.dimension > 0 and manifest.dimension != expected_dimension:
            raise VectorIndexCompatibilityError(
                f"Embedding dimension mismatch: persisted index has dimension {manifest.dimension}, "
                f"configured dimension is {expected_dimension}."
            )

        if not legacy_meta_path.is_file():
            raise CorruptVectorIndexError(
                f"Incomplete legacy vector index: missing metadata file {legacy_meta_path}."
            )
        if _sha256_file(legacy_meta_path) != manifest.metadata_sha256:
            raise CorruptVectorIndexError(
                f"Legacy metadata checksum mismatch for collection {collection_id!r}."
            )

        faiss_index: faiss.IndexFlatIP | None = None
        if manifest.unit_count > 0:
            if not legacy_faiss_path.is_file():
                raise CorruptVectorIndexError(
                    f"Incomplete legacy vector index: missing FAISS file {legacy_faiss_path}."
                )
            if _sha256_file(legacy_faiss_path) != manifest.faiss_sha256:
                raise CorruptVectorIndexError(
                    f"Legacy FAISS checksum mismatch for collection {collection_id!r}."
                )
            try:
                raw_index = faiss.read_index(str(legacy_faiss_path))
            except Exception as exc:
                raise CorruptVectorIndexError(
                    f"Failed to deserialize legacy FAISS index {legacy_faiss_path}: {exc}"
                ) from exc
            if not isinstance(raw_index, faiss.IndexFlatIP):
                raise CorruptVectorIndexError(
                    f"Unexpected legacy FAISS index type {type(raw_index).__name__}."
                )
            if int(raw_index.d) != manifest.dimension or int(raw_index.ntotal) != manifest.unit_count:
                raise CorruptVectorIndexError("Legacy FAISS index shape disagrees with manifest.")
            faiss_index = raw_index

        gens_dir = index_dir / _GENERATIONS_DIRNAME
        gens_dir.mkdir(parents=True, exist_ok=True)
        gen_id, gen_seq = cls._allocate_generation(index_dir)
        staging_dir = gens_dir / f".migrate_{os.getpid()}_{uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        migrating_conn: sqlite3.Connection | None = None
        try:
            staged_meta_path = staging_dir / _META_DB_FILENAME
            migrating_conn = _init_metadata_db(staged_meta_path)
            line_count = 0
            batch_rows: list[tuple[object, ...]] = []

            try:
                with legacy_meta_path.open("rb") as fh:
                    for raw_line in fh:
                        decoded = raw_line.decode("utf-8").strip()
                        if not decoded:
                            raise CorruptVectorIndexError("Unexpected empty line in legacy corpus_meta.jsonl.")
                        meta = VectorChunkMetadata.model_validate_json(decoded)
                        if meta.position != line_count:
                            raise CorruptVectorIndexError(
                                f"Legacy metadata position mismatch at line {line_count}: {meta.position}."
                            )
                        if meta.collection_id != collection_id:
                            raise CorruptVectorIndexError(
                                f"Cross-collection chunk {meta.chunk_id} ({meta.collection_id!r}) in legacy index."
                            )
                        batch_rows.append(
                            (
                                meta.position,
                                meta.collection_id,
                                meta.document_id,
                                meta.page_number,
                                meta.chunk_id,
                                meta.chunk_index,
                                meta.source_type,
                                meta.extraction_method,
                                int(meta.is_partial_page),
                                meta.page_status,
                                meta.text,
                                meta.text_hash,
                            )
                        )
                        line_count += 1
                        if len(batch_rows) >= 256:
                            _insert_metadata_rows(migrating_conn, batch_rows)
                            batch_rows.clear()
                    if batch_rows:
                        _insert_metadata_rows(migrating_conn, batch_rows)
            except CorruptVectorIndexError:
                raise
            except (OSError, UnicodeDecodeError, ValidationError, ValueError, sqlite3.IntegrityError) as exc:
                raise CorruptVectorIndexError(
                    f"Corrupt legacy metadata at line {line_count}: {exc}"
                ) from exc

            if line_count != manifest.unit_count:
                raise CorruptVectorIndexError(
                    f"Legacy metadata row count ({line_count}) disagrees with manifest ({manifest.unit_count})."
                )

            migrating_conn.close()
            migrating_conn = None
            _fsync_file(staged_meta_path)

            metadata_sha = _sha256_file(staged_meta_path)
            faiss_sha = cls._stage_faiss_index(
                faiss_index,
                staging_dir,
                unit_count=manifest.unit_count,
            )
            new_manifest = cls._write_and_validate_manifest(
                staging_dir,
                collection_id=manifest.collection_id,
                embedding_model=manifest.embedding_model,
                dimension=manifest.dimension,
                unit_count=manifest.unit_count,
                corpus_fingerprint=manifest.corpus_fingerprint,
                created_at=manifest.created_at,
                updated_at=_utc_now(),
                generation_id=gen_id,
                metadata_sha256=metadata_sha,
                faiss_sha256=faiss_sha,
            )
            built = cls(
                collection_id=manifest.collection_id,
                embedding_model=manifest.embedding_model,
                dimension=manifest.dimension,
                index_dir=index_dir,
                corpus_fingerprint=manifest.corpus_fingerprint,
                created_at=manifest.created_at,
                updated_at=new_manifest.updated_at,
                faiss_index=faiss_index,
                unit_count=manifest.unit_count,
            )
            built._commit_staged_generation(
                staging_dir,
                gen_id=gen_id,
                gen_seq=gen_seq,
                manifest=new_manifest,
                faiss_index=faiss_index,
                remove_legacy_root_files=True,
            )
            return built
        finally:
            if migrating_conn is not None:
                try:
                    migrating_conn.close()
                except sqlite3.Error:
                    pass
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    @classmethod
    def _load_committed_v2(
        cls,
        index_dir: Path,
        collection_id: str,
        *,
        expected_embedding_model: str | None,
        expected_dimension: int | None,
    ) -> VectorCollectionIndex:
        for attempt in range(3):
            pointer = cls._read_active_pointer(index_dir, expected_collection_id=collection_id)
            gen_dir = index_dir / _GENERATIONS_DIRNAME / pointer.active_generation
            if not gen_dir.is_dir():
                raise CorruptVectorIndexError(
                    f"Active generation {pointer.active_generation!r} missing at {gen_dir}."
                )

            lease = _try_acquire_reader_lease(gen_dir)
            # Guard against a concurrent writer swapping active.json + cleaning gen_dir mid-open.
            try:
                rechecked = cls._read_active_pointer(index_dir, expected_collection_id=collection_id)
            except Exception:
                _release_reader_lease(lease)
                raise
            if rechecked.active_generation != pointer.active_generation and attempt < 2:
                _release_reader_lease(lease)
                continue

            try:
                manifest, faiss_index, meta_conn = _verify_generation_dir(
                    gen_dir,
                    collection_id=collection_id,
                    expected_embedding_model=expected_embedding_model,
                    expected_dimension=expected_dimension,
                )
                if manifest.generation_id is not None and manifest.generation_id != pointer.active_generation:
                    meta_conn.close()
                    raise CorruptVectorIndexError(
                        f"Generation ID mismatch between pointer ({pointer.active_generation!r}) "
                        f"and manifest ({manifest.generation_id!r})."
                    )
            except Exception:
                _release_reader_lease(lease)
                raise

            return cls(
                collection_id=manifest.collection_id,
                embedding_model=manifest.embedding_model,
                dimension=manifest.dimension,
                index_dir=index_dir,
                corpus_fingerprint=manifest.corpus_fingerprint,
                created_at=manifest.created_at,
                updated_at=manifest.updated_at,
                faiss_index=faiss_index,
                unit_count=manifest.unit_count,
                active_generation=pointer.active_generation,
                generation_seq=pointer.generation_seq,
                meta_conn=meta_conn,
                meta_db_path=gen_dir / _META_DB_FILENAME,
                readonly_committed=True,
                reader_lease=lease,
                expected_active_generation=pointer.active_generation,
            )

        raise CorruptVectorIndexError(
            f"Unable to obtain consistent active generation snapshot for {collection_id!r}."
        )

    @classmethod
    def load(
        cls,
        config: Config | IntelligenceConfig,
        collection_id: str,
        *,
        expected_embedding_model: str | None = None,
        expected_dimension: int | None = None,
    ) -> VectorCollectionIndex:
        """Load and validate ONLY the committed active generation (or safely migrate legacy v1)."""
        return cls._load_internal(
            config,
            collection_id,
            expected_embedding_model=expected_embedding_model,
            expected_dimension=expected_dimension,
            writer_locked=False,
        )

    @classmethod
    def _load_internal(
        cls,
        config: Config | IntelligenceConfig,
        collection_id: str,
        *,
        expected_embedding_model: str | None = None,
        expected_dimension: int | None = None,
        writer_locked: bool = False,
    ) -> VectorCollectionIndex:
        if not isinstance(collection_id, str) or not collection_id.strip():
            raise ValueError("collection_id must be a nonblank string")

        index_dir = collection_vector_index_dir(config, collection_id)
        active_path = index_dir / _ACTIVE_POINTER_FILENAME
        legacy_manifest_path = index_dir / _MANIFEST_FILENAME

        req_model = (
            expected_embedding_model
            if expected_embedding_model is not None
            else (config.embedding_model if isinstance(config, IntelligenceConfig) else None)
        )
        req_dim = (
            expected_dimension
            if expected_dimension is not None
            else resolve_embedding_dimension(
                req_model or "text-embedding-3-small",
                config.embedding_dimensions if isinstance(config, IntelligenceConfig) else None,
            )
            if req_model is not None
            else None
        )

        if not active_path.is_file():
            if legacy_manifest_path.is_file():
                return cls._migrate_legacy_v1_index(
                    config,
                    index_dir,
                    collection_id,
                    expected_embedding_model=req_model,
                    expected_dimension=req_dim,
                    writer_locked=writer_locked,
                )
            raise VectorIndexNotFoundError(
                f"Vector index not found for collection {collection_id!r} at {index_dir}."
            )

        return cls._load_committed_v2(
            index_dir,
            collection_id,
            expected_embedding_model=req_model,
            expected_dimension=req_dim,
        )

    @classmethod
    async def build_from_reader(
        cls,
        reader: CollectionReader,
        embedding_service: EmbeddingProvider,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
    ) -> VectorCollectionIndex:
        """Stream chunks in bounded batches into an isolated generation under cross-process lock."""
        index_dir = collection_vector_index_dir(config, reader.collection_id)
        async with _async_collection_writer_lock(index_dir):
            return await cls._build_from_reader_locked(
                reader,
                embedding_service,
                config,
                batch_size=batch_size,
            )

    @classmethod
    async def _build_from_reader_locked(
        cls,
        reader: CollectionReader,
        embedding_service: EmbeddingProvider,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
    ) -> VectorCollectionIndex:
        """Stream chunks in bounded batches into an isolated generation and commit atomically."""
        collection_id = reader.collection_id
        effective_batch = batch_size if batch_size is not None else config.embedding_batch_size
        if type(effective_batch) is not int or effective_batch < 1:
            raise ValueError("batch_size must be a positive integer.")

        model_name = embedding_service.model_name
        expected_dim = (
            embedding_service.expected_dimension
            if embedding_service.expected_dimension is not None
            else KNOWN_EMBEDDING_DIMENSIONS.get(model_name, 0)
        )
        index_dir = collection_vector_index_dir(config, collection_id)
        gens_dir = index_dir / _GENERATIONS_DIRNAME
        gens_dir.mkdir(parents=True, exist_ok=True)
        gen_id, gen_seq = cls._allocate_generation(index_dir)
        staging_dir = gens_dir / f".staging_{os.getpid()}_{uuid4().hex[:8]}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        partial_pages = _collect_partial_pages(reader)
        page_cache = _BoundedPageCache(reader)
        staged_meta_path = staging_dir / _META_DB_FILENAME
        meta_conn: sqlite3.Connection | None = None

        faiss_index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(expected_dim) if expected_dim > 0 else None
        )
        actual_dim = expected_dim
        next_pos = 0
        now_iso = _utc_now()
        fingerprint_hasher = hashlib.sha256()

        try:
            meta_conn = _init_metadata_db(staged_meta_path)

            for raw_batch in _batched(reader.iter_chunks(), effective_batch):
                unique_chunks: list[ChunkRecord] = []
                batch_seen: dict[str, tuple[str, str, int, int]] = {}
                batch_hashes: dict[str, str] = {}
                batch_page_statuses: dict[tuple[str, int], Literal["processed", "failed", "missing"]] = {}
                batch_ext_methods: dict[tuple[str, int], str | None] = {}

                for chunk in raw_batch:
                    if chunk.collection_id != collection_id:
                        raise ValueError(
                            f"Chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, "
                            f"expected {collection_id!r}."
                        )
                    t_hash = _sha256_text(chunk.text)
                    sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)

                    existing_sig = batch_seen.get(chunk.chunk_id)
                    if existing_sig is None:
                        row = meta_conn.execute(
                            "SELECT text_hash, document_id, page_number, chunk_index FROM chunk_metadata WHERE chunk_id = ?",
                            (chunk.chunk_id,),
                        ).fetchone()
                        if row is not None:
                            existing_sig = (str(row[0]), str(row[1]), int(row[2]), int(row[3]))

                    if existing_sig is not None:
                        if existing_sig == sig:
                            continue
                        raise VectorIndexConflictError(
                            f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in collection {collection_id!r}."
                        )

                    batch_seen[chunk.chunk_id] = sig
                    batch_hashes[chunk.chunk_id] = t_hash
                    unique_chunks.append(chunk)

                    page_key = (chunk.document_id, chunk.page_number)
                    if page_key not in batch_page_statuses:
                        page_rec = page_cache.get(chunk.document_id, chunk.page_number)
                        if page_rec is None:
                            logger.warning(
                                "Missing source PageRecord for (%s, %s, p.%s) during indexing.",
                                collection_id,
                                chunk.document_id,
                                chunk.page_number,
                            )
                            batch_page_statuses[page_key] = "missing"
                            batch_ext_methods[page_key] = None
                        else:
                            batch_page_statuses[page_key] = page_rec.status
                            batch_ext_methods[page_key] = page_rec.extraction_method

                if not unique_chunks:
                    continue

                emb_result = await embedding_service.embed_texts(
                    [c.text for c in unique_chunks],
                    collection_id=collection_id,
                    operation="embeddings",
                )
                if emb_result.vectors.shape[0] != len(unique_chunks):
                    raise VectorIndexError(
                        f"Embedding service returned {emb_result.vectors.shape[0]} vectors "
                        f"for {len(unique_chunks)} chunks."
                    )

                if actual_dim == 0:
                    actual_dim = emb_result.dimension
                    faiss_index = faiss.IndexFlatIP(actual_dim)
                elif emb_result.dimension != actual_dim:
                    raise VectorIndexCompatibilityError(
                        f"Embedding dimension mismatch while building index: "
                        f"expected {actual_dim}, got {emb_result.dimension}."
                    )
                elif faiss_index is None:
                    faiss_index = faiss.IndexFlatIP(actual_dim)

                db_rows: list[tuple[object, ...]] = []
                fp_lines: list[str] = []
                for chunk in unique_chunks:
                    t_hash = batch_hashes[chunk.chunk_id]
                    page_key = (chunk.document_id, chunk.page_number)
                    db_rows.append(
                        (
                            next_pos,
                            chunk.collection_id,
                            chunk.document_id,
                            chunk.page_number,
                            chunk.chunk_id,
                            chunk.chunk_index,
                            "chunk",
                            batch_ext_methods.get(page_key),
                            int(page_key in partial_pages),
                            batch_page_statuses.get(page_key, "processed"),
                            chunk.text,
                            t_hash,
                        )
                    )
                    fp_lines.append(
                        f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                        f"{chunk.chunk_index}\t{t_hash}\n"
                    )
                    next_pos += 1

                _insert_metadata_rows(meta_conn, db_rows)
                faiss_index.add(np.ascontiguousarray(emb_result.vectors, dtype=np.float32))
                for line in fp_lines:
                    fingerprint_hasher.update(line.encode("utf-8"))

            meta_conn.close()
            meta_conn = None
            _fsync_file(staged_meta_path)

            unit_count = next_pos
            corpus_fp = (
                f"empty:{fingerprint_hasher.hexdigest()}"
                if unit_count == 0
                else fingerprint_hasher.hexdigest()
            )
            metadata_sha = _sha256_file(staged_meta_path)
            faiss_sha = cls._stage_faiss_index(
                faiss_index,
                staging_dir,
                unit_count=unit_count,
            )
            manifest = cls._write_and_validate_manifest(
                staging_dir,
                collection_id=collection_id,
                embedding_model=model_name,
                dimension=actual_dim,
                unit_count=unit_count,
                corpus_fingerprint=corpus_fp,
                created_at=now_iso,
                updated_at=now_iso,
                generation_id=gen_id,
                metadata_sha256=metadata_sha,
                faiss_sha256=faiss_sha,
            )

            built = cls(
                collection_id=collection_id,
                embedding_model=model_name,
                dimension=actual_dim,
                index_dir=index_dir,
                corpus_fingerprint=corpus_fp,
                created_at=now_iso,
                updated_at=now_iso,
                faiss_index=(faiss_index if unit_count > 0 else None),
                unit_count=unit_count,
            )
            built._commit_staged_generation(
                staging_dir,
                gen_id=gen_id,
                gen_seq=gen_seq,
                manifest=manifest,
                faiss_index=(faiss_index if unit_count > 0 else None),
                remove_legacy_root_files=True,
            )
            return built
        finally:
            if meta_conn is not None:
                try:
                    meta_conn.close()
                except sqlite3.Error:
                    pass
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

    @classmethod
    async def update_from_reader(
        cls,
        reader: CollectionReader,
        embedding_service: EmbeddingProvider,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
        force_rebuild: bool = False,
    ) -> VectorCollectionIndex:
        """Incrementally append net-new chunks or rebuild under cross-process collection writer lock."""
        collection_id = reader.collection_id
        index_dir = collection_vector_index_dir(config, collection_id)
        async with _async_collection_writer_lock(index_dir):
            if force_rebuild or not cls.exists(config, collection_id):
                return await cls._build_from_reader_locked(
                    reader,
                    embedding_service,
                    config,
                    batch_size=batch_size,
                )

            existing = cls._load_internal(
                config,
                collection_id,
                expected_embedding_model=embedding_service.model_name,
                expected_dimension=embedding_service.expected_dimension,
                writer_locked=True,
            )

            # Disk-backed verification table avoids keeping N chunk_id strings in Python RAM.
            verify_temp_dir = tempfile.mkdtemp(prefix="ledis_vec_verify_")
            verify_conn: sqlite3.Connection | None = None
            live_hasher = hashlib.sha256()
            live_count = 0
            matched_existing = 0
            has_new_chunks = False
            needs_full_rebuild = False

            try:
                verify_conn = _connect_sqlite(Path(verify_temp_dir) / "verify.sqlite3", read_only=False)
                verify_conn.executescript(_TEMP_SEEN_SCHEMA)
                verify_conn.execute("BEGIN IMMEDIATE")

                for chunk in reader.iter_chunks():
                    if chunk.collection_id != collection_id:
                        raise ValueError(
                            f"Chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, expected {collection_id!r}."
                        )
                    t_hash = _sha256_text(chunk.text)
                    seen_row = verify_conn.execute(
                        "SELECT text_hash, document_id, page_number, chunk_index FROM seen_live WHERE chunk_id = ?",
                        (chunk.chunk_id,),
                    ).fetchone()
                    if seen_row is not None:
                        if (str(seen_row[0]), str(seen_row[1]), int(seen_row[2]), int(seen_row[3])) != (
                            t_hash,
                            chunk.document_id,
                            chunk.page_number,
                            chunk.chunk_index,
                        ):
                            needs_full_rebuild = True
                            break
                        continue

                    verify_conn.execute(
                        "INSERT INTO seen_live (chunk_id, text_hash, document_id, page_number, chunk_index) VALUES (?, ?, ?, ?, ?)",
                        (chunk.chunk_id, t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index),
                    )
                    live_count += 1
                    live_hasher.update(
                        (
                            f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                            f"{chunk.chunk_index}\t{t_hash}\n"
                        ).encode("utf-8")
                    )
                    old_sig = existing._lookup_chunk_signature(chunk.chunk_id)
                    if old_sig is None:
                        has_new_chunks = True
                    elif old_sig != (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index):
                        needs_full_rebuild = True
                        break
                    else:
                        matched_existing += 1

                verify_conn.commit()
            except Exception:
                if verify_conn is not None:
                    try:
                        verify_conn.rollback()
                    except sqlite3.Error:
                        pass
                existing.close()
                raise
            finally:
                if verify_conn is not None:
                    try:
                        verify_conn.close()
                    except sqlite3.Error:
                        pass
                shutil.rmtree(verify_temp_dir, ignore_errors=True)

            if not needs_full_rebuild and matched_existing != existing.unit_count:
                needs_full_rebuild = True

            if needs_full_rebuild:
                existing.close()
                return await cls._build_from_reader_locked(
                    reader,
                    embedding_service,
                    config,
                    batch_size=batch_size,
                )

            live_fingerprint = (
                f"empty:{live_hasher.hexdigest()}" if live_count == 0 else live_hasher.hexdigest()
            )
            if not has_new_chunks:
                return existing

            # Append only unseen chunks into a staged copy-on-write clone, never mutating active generation.
            effective_batch = batch_size if batch_size is not None else config.embedding_batch_size
            partial_pages = _collect_partial_pages(reader)
            page_cache = _BoundedPageCache(reader)

            def _iter_new_chunks() -> Iterator[ChunkRecord]:
                for chunk in reader.iter_chunks():
                    if existing.has_chunk(chunk.chunk_id):
                        continue
                    yield chunk

            try:
                for new_batch in _batched(_iter_new_chunks(), effective_batch):
                    # Deduplicate repeated chunk_id within same reader stream before calling embed_texts.
                    deduped_batch: list[ChunkRecord] = []
                    seen_batch_ids: set[str] = set()
                    for chunk in new_batch:
                        if existing.has_chunk(chunk.chunk_id) or chunk.chunk_id in seen_batch_ids:
                            continue
                        seen_batch_ids.add(chunk.chunk_id)
                        deduped_batch.append(chunk)
                    if not deduped_batch:
                        continue

                    emb_result = await embedding_service.embed_texts(
                        [c.text for c in deduped_batch],
                        collection_id=collection_id,
                        operation="embeddings",
                    )
                    page_statuses: dict[tuple[str, int], Literal["processed", "failed", "missing"]] = {}
                    ext_methods: dict[tuple[str, int], str | None] = {}
                    for chunk in deduped_batch:
                        page_key = (chunk.document_id, chunk.page_number)
                        if page_key not in page_statuses:
                            page_rec = page_cache.get(chunk.document_id, chunk.page_number)
                            if page_rec is None:
                                page_statuses[page_key] = "missing"
                                ext_methods[page_key] = None
                            else:
                                page_statuses[page_key] = page_rec.status
                                ext_methods[page_key] = page_rec.extraction_method
                    existing.add_embeddings(
                        deduped_batch,
                        emb_result.vectors,
                        page_statuses=page_statuses,
                        extraction_methods=ext_methods,
                        partial_pages=partial_pages,
                    )

                existing._corpus_fingerprint = live_fingerprint
                existing._needs_fingerprint_recompute = False
                existing._save_locked()
                return existing
            except Exception:
                existing.close()
                raise


async def build_or_load_vector_index(
    reader: CollectionReader,
    embedding_service: EmbeddingProvider,
    config: IntelligenceConfig,
    *,
    force_rebuild: bool = False,
    batch_size: int | None = None,
) -> VectorCollectionIndex:
    """Load an existing compatible vector index or build/update it from CollectionReader."""
    return await VectorCollectionIndex.update_from_reader(
        reader,
        embedding_service,
        config,
        batch_size=batch_size,
        force_rebuild=force_rebuild,
    )


def search_vector_index(
    index: VectorCollectionIndex,
    query_vector: np.ndarray | Sequence[float],
    *,
    top_k: int = 8,
    filters: RetrievalFilter | None = None,
) -> tuple[VectorSearchHit, ...]:
    """Functional helper mirroring the planned B2.3 retrieval interface."""
    return index.search(query_vector, top_k=top_k, filters=filters)


def fetch_source_page(
    reader: CollectionReader,
    hit: VectorSearchHit,
) -> PageRecord | None:
    """Resolve the original 1-based PageRecord for a search hit, returning None if absent."""
    if hit.collection_id != reader.collection_id:
        raise ValueError(
            f"Search hit {hit.chunk_id} belongs to {hit.collection_id!r}, "
            f"expected {reader.collection_id!r}."
        )
    try:
        return reader.get_page(hit.document_id, hit.page_number)
    except KeyError:
        return None
