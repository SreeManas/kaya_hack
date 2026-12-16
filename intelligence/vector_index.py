"""Persistent, collection-isolated FAISS IndexFlatIP vector index with streaming builds."""

from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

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

VECTOR_INDEX_FORMAT_VERSION = 1
_META_FILENAME = "corpus_meta.jsonl"
_FAISS_FILENAME = "vector.faiss"
_MANIFEST_FILENAME = "manifest.json"
_HASH_CHUNK_BYTES = 65_536
_PAGE_CACHE_CAPACITY = 512


class VectorIndexError(RuntimeError):
    """Base error for vector index construction, validation, loading, or search."""


class VectorIndexNotFoundError(VectorIndexError, FileNotFoundError):
    """Requested collection vector index does not exist on disk."""


class CorruptVectorIndexError(VectorIndexError):
    """Persisted FAISS, metadata, or manifest file is corrupt, incomplete, or fails checksum."""


class VectorIndexCompatibilityError(VectorIndexError):
    """Persisted index disagrees on collection_id, embedding_model, dimension, or format version."""


class VectorIndexConflictError(VectorIndexError):
    """Conflicting update encountered for an already-indexed permanent chunk_id."""


class VectorChunkMetadata(PageSource):
    """One serialized metadata row aligned to a 0-based FAISS vector position."""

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
    """Integrity and compatibility manifest for a persisted collection FAISS index."""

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

        # Lightweight filter/lookup state keyed by 0-based FAISS row position.
        self._disk_meta_path: Path | None = None
        self._disk_offsets: list[int] = []
        self._pending_lines: dict[int, str] = {}
        self._doc_ids: list[str] = []
        self._page_numbers: list[int] = []
        self._source_types: list[Literal["chunk", "table"]] = []
        self._extraction_methods: list[str | None] = []
        self._chunk_identity: dict[str, tuple[str, str, int, int]] = {}
        self._fingerprint_hasher = hashlib.sha256()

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
        return len(self._doc_ids)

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

    def has_chunk(self, chunk_id: str) -> bool:
        return chunk_id in self._chunk_identity

    def _next_position(self) -> int:
        return len(self._doc_ids)

    def _append_metadata_state(self, meta: VectorChunkMetadata, *, line_json: str, disk_offset: int | None) -> None:
        self._doc_ids.append(meta.document_id)
        self._page_numbers.append(meta.page_number)
        self._source_types.append(meta.source_type)
        self._extraction_methods.append(meta.extraction_method)
        self._chunk_identity[meta.chunk_id] = (
            meta.text_hash,
            meta.document_id,
            meta.page_number,
            meta.chunk_index,
        )
        if disk_offset is not None:
            self._disk_offsets.append(disk_offset)
        else:
            self._pending_lines[meta.position] = line_json

        fingerprint_line = (
            f"{meta.chunk_id}\t{meta.document_id}\t{meta.page_number}\t"
            f"{meta.chunk_index}\t{meta.text_hash}\n"
        )
        self._fingerprint_hasher.update(fingerprint_line.encode("utf-8"))
        self._corpus_fingerprint = self._fingerprint_hasher.hexdigest()

    def _read_metadata_at(self, position: int) -> VectorChunkMetadata:
        if position < 0 or position >= self.unit_count:
            raise CorruptVectorIndexError(f"Vector position {position} out of range [0, {self.unit_count}).")
        pending_line = self._pending_lines.get(position)
        if pending_line is not None:
            return VectorChunkMetadata.model_validate_json(pending_line)

        if self._disk_meta_path is None or position >= len(self._disk_offsets):
            raise CorruptVectorIndexError(
                f"Metadata offset missing for vector position {position} in collection {self._collection_id!r}."
            )
        offset = self._disk_offsets[position]
        try:
            with self._disk_meta_path.open("rb") as fh:
                fh.seek(offset)
                raw_line = fh.readline()
            return VectorChunkMetadata.model_validate_json(raw_line.decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            raise CorruptVectorIndexError(
                f"Failed to read corrupt metadata at position {position}: {exc}"
            ) from exc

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
        """Validate, normalize, deduplicate, and append chunk embeddings in batch order."""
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

        keep_rows: list[int] = []
        keep_metadata: list[tuple[VectorChunkMetadata, str]] = []
        skipped_duplicates = 0
        batch_seen: dict[str, tuple[str, str, int, int]] = {}
        next_pos = self._next_position()

        for row_idx, chunk in enumerate(chunks):
            if chunk.collection_id != self._collection_id:
                raise ValueError(
                    f"Chunk {chunk.chunk_id} belongs to collection {chunk.collection_id!r}, "
                    f"expected {self._collection_id!r}."
                )
            t_hash = _sha256_text(chunk.text)
            incoming_sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)

            existing_sig = self._chunk_identity.get(chunk.chunk_id) or batch_seen.get(chunk.chunk_id)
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

            meta = VectorChunkMetadata(
                position=next_pos,
                collection_id=chunk.collection_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                chunk_index=chunk.chunk_index,
                source_type=source_type,
                extraction_method=ext_method,
                is_partial_page=is_partial,
                page_status=page_status,
                text=chunk.text,
                text_hash=t_hash,
            )
            keep_rows.append(row_idx)
            keep_metadata.append((meta, meta.model_dump_json()))
            next_pos += 1

        if not keep_rows:
            return AddEmbeddingsResult(added=0, skipped_duplicates=skipped_duplicates)

        selected_vectors = np.ascontiguousarray(normalized_vectors[keep_rows], dtype=np.float32)
        self._faiss_index.add(selected_vectors)
        for meta, line_json in keep_metadata:
            self._append_metadata_state(meta, line_json=line_json, disk_offset=None)
        self._updated_at = _utc_now()

        return AddEmbeddingsResult(added=len(keep_rows), skipped_duplicates=skipped_duplicates)

    def _matches_filter(self, pos: int, filters: RetrievalFilter) -> bool:
        if filters.document_ids is not None and self._doc_ids[pos] not in filters.document_ids:
            return False
        page_num = self._page_numbers[pos]
        if filters.min_page is not None and page_num < filters.min_page:
            return False
        if filters.max_page is not None and page_num > filters.max_page:
            return False
        if filters.source_types is not None and self._source_types[pos] not in filters.source_types:
            return False
        if filters.extraction_methods is not None:
            method = self._extraction_methods[pos]
            if method is None or method not in filters.extraction_methods:
                return False
        return True

    def search(
        self,
        query_vector: np.ndarray | Sequence[float],
        *,
        top_k: int = 8,
        filters: RetrievalFilter | None = None,
    ) -> tuple[VectorSearchHit, ...]:
        """Search exact cosine similarity over indexed chunks with optional metadata filtering."""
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

        if self.unit_count == 0 or self._faiss_index is None or self._faiss_index.ntotal == 0:
            return ()

        if filters is not None:
            matching_positions = [
                pos for pos in range(self.unit_count) if self._matches_filter(pos, filters)
            ]
            if not matching_positions:
                return ()
            k = min(top_k, len(matching_positions))
            selector = faiss.IDSelectorBatch(matching_positions)
            params = faiss.SearchParameters(sel=selector)
            scores, ids = self._faiss_index.search(q_vec, k, params=params)
        else:
            k = min(top_k, self.unit_count)
            scores, ids = self._faiss_index.search(q_vec, k)

        hits: list[VectorSearchHit] = []
        for rank_idx, (raw_score, raw_pos) in enumerate(zip(scores[0], ids[0]), start=1):
            pos = int(raw_pos)
            if pos < 0:
                continue
            meta = self._read_metadata_at(pos)
            if meta.collection_id != self._collection_id:
                raise CorruptVectorIndexError(
                    f"Cross-collection metadata detected at position {pos}: "
                    f"found {meta.collection_id!r}, expected {self._collection_id!r}."
                )
            clamped_score = float(max(-1.0, min(1.0, float(raw_score))))
            hits.append(meta.to_search_hit(score=clamped_score, rank=rank_idx))
        return tuple(hits)

    def save(self) -> Path:
        """Atomically persist vector.faiss, corpus_meta.jsonl, and manifest.json to disk."""
        self._index_dir.mkdir(parents=True, exist_ok=True)
        suffix = f".tmp.{os.getpid()}.{uuid4().hex[:8]}"
        meta_path = self._index_dir / _META_FILENAME
        faiss_path = self._index_dir / _FAISS_FILENAME
        manifest_path = self._index_dir / _MANIFEST_FILENAME

        tmp_meta = self._index_dir / f"{_META_FILENAME}{suffix}"
        tmp_faiss = self._index_dir / f"{_FAISS_FILENAME}{suffix}"
        tmp_manifest = self._index_dir / f"{_MANIFEST_FILENAME}{suffix}"

        new_offsets: list[int] = []
        try:
            with tmp_meta.open("wb") as out_fh:
                if self._disk_meta_path is not None and self._disk_offsets:
                    with self._disk_meta_path.open("rb") as in_fh:
                        for offset in self._disk_offsets:
                            in_fh.seek(offset)
                            line_bytes = in_fh.readline()
                            new_offsets.append(out_fh.tell())
                            out_fh.write(line_bytes)

                for pos in range(len(self._disk_offsets), self.unit_count):
                    line_json = self._pending_lines.get(pos)
                    if line_json is None:
                        raise CorruptVectorIndexError(f"Missing pending metadata for position {pos}.")
                    encoded = (line_json + "\n").encode("utf-8")
                    new_offsets.append(out_fh.tell())
                    out_fh.write(encoded)
                out_fh.flush()

            metadata_sha = _sha256_file(tmp_meta)

            faiss_sha: str | None = None
            if self.unit_count > 0:
                if self._faiss_index is None or self._faiss_index.ntotal != self.unit_count:
                    raise CorruptVectorIndexError(
                        f"FAISS vector count mismatch during save: index has "
                        f"{self._faiss_index.ntotal if self._faiss_index else 0}, expected {self.unit_count}."
                    )
                faiss.write_index(self._faiss_index, str(tmp_faiss))
                faiss_sha = _sha256_file(tmp_faiss)

            manifest = VectorIndexManifest(
                format_version=VECTOR_INDEX_FORMAT_VERSION,
                collection_id=self._collection_id,
                embedding_model=self._embedding_model,
                dimension=self._dimension,
                unit_count=self.unit_count,
                corpus_fingerprint=self._corpus_fingerprint,
                created_at=self._created_at,
                updated_at=self._updated_at,
                metadata_sha256=metadata_sha,
                faiss_sha256=faiss_sha,
            )
            tmp_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

            os.replace(tmp_meta, meta_path)
            if self.unit_count > 0:
                os.replace(tmp_faiss, faiss_path)
            elif faiss_path.exists():
                faiss_path.unlink()
            os.replace(tmp_manifest, manifest_path)

            self._disk_meta_path = meta_path
            self._disk_offsets = new_offsets
            self._pending_lines.clear()
            return self._index_dir
        finally:
            for tmp in (tmp_meta, tmp_faiss, tmp_manifest):
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    @classmethod
    def exists(cls, config: Config | IntelligenceConfig, collection_id: str) -> bool:
        index_dir = collection_vector_index_dir(config, collection_id)
        return (index_dir / _MANIFEST_FILENAME).is_file()

    @classmethod
    def load(
        cls,
        config: Config | IntelligenceConfig,
        collection_id: str,
        *,
        expected_embedding_model: str | None = None,
        expected_dimension: int | None = None,
    ) -> VectorCollectionIndex:
        """Load and strictly validate a collection's persisted FAISS index and metadata."""
        if not isinstance(collection_id, str) or not collection_id.strip():
            raise ValueError("collection_id must be a nonblank string")

        index_dir = collection_vector_index_dir(config, collection_id)
        manifest_path = index_dir / _MANIFEST_FILENAME
        meta_path = index_dir / _META_FILENAME
        faiss_path = index_dir / _FAISS_FILENAME

        if not manifest_path.is_file():
            raise VectorIndexNotFoundError(
                f"Vector index manifest not found for collection {collection_id!r} at {manifest_path}."
            )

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

        req_model = (
            expected_embedding_model
            if expected_embedding_model is not None
            else (config.embedding_model if isinstance(config, IntelligenceConfig) else None)
        )
        if req_model is not None and manifest.embedding_model != req_model.strip():
            raise VectorIndexCompatibilityError(
                f"Embedding model mismatch: persisted index uses {manifest.embedding_model!r}, "
                f"configured model is {req_model.strip()!r}."
            )

        req_dim = (
            expected_dimension
            if expected_dimension is not None
            else (
                resolve_embedding_dimension(
                    req_model or manifest.embedding_model,
                    config.embedding_dimensions if isinstance(config, IntelligenceConfig) else None,
                )
            )
        )
        if (
            req_dim is not None
            and manifest.dimension > 0
            and manifest.dimension != req_dim
        ):
            raise VectorIndexCompatibilityError(
                f"Embedding dimension mismatch: persisted index has dimension {manifest.dimension}, "
                f"configured dimension is {req_dim}."
            )

        if not meta_path.is_file():
            raise CorruptVectorIndexError(
                f"Incomplete vector index: missing metadata file {meta_path}."
            )
        actual_meta_sha = _sha256_file(meta_path)
        if actual_meta_sha != manifest.metadata_sha256:
            raise CorruptVectorIndexError(
                f"Metadata checksum mismatch for collection {collection_id!r}; index file may be corrupt or stale."
            )

        faiss_index: faiss.IndexFlatIP | None = None
        if manifest.unit_count > 0:
            if not faiss_path.is_file():
                raise CorruptVectorIndexError(
                    f"Incomplete vector index: missing FAISS file {faiss_path}."
                )
            actual_faiss_sha = _sha256_file(faiss_path)
            if actual_faiss_sha != manifest.faiss_sha256:
                raise CorruptVectorIndexError(
                    f"FAISS checksum mismatch for collection {collection_id!r}; index file may be corrupt."
                )
            try:
                raw_index = faiss.read_index(str(faiss_path))
            except Exception as exc:
                raise CorruptVectorIndexError(
                    f"Failed to deserialize FAISS index {faiss_path}: {exc}"
                ) from exc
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

        loaded = cls(
            collection_id=manifest.collection_id,
            embedding_model=manifest.embedding_model,
            dimension=manifest.dimension,
            index_dir=index_dir,
            corpus_fingerprint=manifest.corpus_fingerprint,
            created_at=manifest.created_at,
            updated_at=manifest.updated_at,
            faiss_index=faiss_index,
        )
        loaded._disk_meta_path = meta_path

        seen_chunks: set[str] = set()
        line_count = 0
        try:
            with meta_path.open("rb") as fh:
                while True:
                    offset = fh.tell()
                    raw_line = fh.readline()
                    if not raw_line:
                        break
                    decoded = raw_line.decode("utf-8").strip()
                    if not decoded:
                        raise CorruptVectorIndexError("Unexpected empty line inside corpus_meta.jsonl.")
                    meta = VectorChunkMetadata.model_validate_json(decoded)
                    if meta.position != line_count:
                        raise CorruptVectorIndexError(
                            f"Metadata position mismatch at line {line_count}: found position={meta.position}."
                        )
                    if meta.collection_id != collection_id:
                        raise CorruptVectorIndexError(
                            f"Cross-collection chunk {meta.chunk_id} ({meta.collection_id!r}) in index."
                        )
                    if meta.chunk_id in seen_chunks:
                        raise CorruptVectorIndexError(
                            f"Duplicate chunk_id {meta.chunk_id!r} inside persisted metadata."
                        )
                    seen_chunks.add(meta.chunk_id)
                    loaded._append_metadata_state(meta, line_json=decoded, disk_offset=offset)
                    line_count += 1
        except CorruptVectorIndexError:
            raise
        except (OSError, UnicodeDecodeError, ValidationError, ValueError) as exc:
            raise CorruptVectorIndexError(
                f"Corrupt metadata row at line {line_count}: {exc}"
            ) from exc

        if line_count != manifest.unit_count:
            raise CorruptVectorIndexError(
                f"Metadata line count ({line_count}) disagrees with manifest unit_count ({manifest.unit_count})."
            )
        # Restore exact persisted fingerprint without overwriting after appending lines.
        loaded._corpus_fingerprint = manifest.corpus_fingerprint
        return loaded

    @classmethod
    async def build_from_reader(
        cls,
        reader: CollectionReader,
        embedding_service: EmbeddingProvider,
        config: IntelligenceConfig,
        *,
        batch_size: int | None = None,
    ) -> VectorCollectionIndex:
        """Stream chunks from CollectionReader in bounded batches, build FAISS index, and persist atomically."""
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
        index_dir.mkdir(parents=True, exist_ok=True)

        partial_pages = _collect_partial_pages(reader)
        page_cache = _BoundedPageCache(reader)

        suffix = f".build.{os.getpid()}.{uuid4().hex[:8]}"
        tmp_meta = index_dir / f"{_META_FILENAME}{suffix}"
        tmp_faiss = index_dir / f"{_FAISS_FILENAME}{suffix}"
        tmp_manifest = index_dir / f"{_MANIFEST_FILENAME}{suffix}"

        meta_path = index_dir / _META_FILENAME
        faiss_path = index_dir / _FAISS_FILENAME
        manifest_path = index_dir / _MANIFEST_FILENAME

        seen_chunks: dict[str, tuple[str, str, int, int]] = {}
        doc_ids: list[str] = []
        page_numbers: list[int] = []
        source_types: list[Literal["chunk", "table"]] = []
        extraction_methods: list[str | None] = []
        offsets: list[int] = []
        fingerprint_hasher = hashlib.sha256()

        faiss_index: faiss.IndexFlatIP | None = (
            faiss.IndexFlatIP(expected_dim) if expected_dim > 0 else None
        )
        actual_dim = expected_dim
        next_pos = 0
        now_iso = _utc_now()

        try:
            with tmp_meta.open("wb") as out_fh:
                for raw_batch in _batched(reader.iter_chunks(), effective_batch):
                    unique_chunks: list[ChunkRecord] = []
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
                        existing_sig = seen_chunks.get(chunk.chunk_id)
                        if existing_sig is not None:
                            if existing_sig == sig:
                                continue
                            raise VectorIndexConflictError(
                                f"Conflicting duplicate chunk_id {chunk.chunk_id!r} in collection {collection_id!r}."
                            )
                        seen_chunks[chunk.chunk_id] = sig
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

                    faiss_index.add(np.ascontiguousarray(emb_result.vectors, dtype=np.float32))

                    for chunk in unique_chunks:
                        t_hash = seen_chunks[chunk.chunk_id][0]
                        page_key = (chunk.document_id, chunk.page_number)
                        meta = VectorChunkMetadata(
                            position=next_pos,
                            collection_id=chunk.collection_id,
                            document_id=chunk.document_id,
                            page_number=chunk.page_number,
                            chunk_id=chunk.chunk_id,
                            chunk_index=chunk.chunk_index,
                            source_type="chunk",
                            extraction_method=batch_ext_methods.get(page_key),
                            is_partial_page=(page_key in partial_pages),
                            page_status=batch_page_statuses.get(page_key, "processed"),
                            text=chunk.text,
                            text_hash=t_hash,
                        )
                        encoded = (meta.model_dump_json() + "\n").encode("utf-8")
                        offsets.append(out_fh.tell())
                        out_fh.write(encoded)

                        doc_ids.append(meta.document_id)
                        page_numbers.append(meta.page_number)
                        source_types.append(meta.source_type)
                        extraction_methods.append(meta.extraction_method)
                        fingerprint_hasher.update(
                            (
                                f"{meta.chunk_id}\t{meta.document_id}\t{meta.page_number}\t"
                                f"{meta.chunk_index}\t{meta.text_hash}\n"
                            ).encode("utf-8")
                        )
                        next_pos += 1
                out_fh.flush()

            unit_count = next_pos
            corpus_fp = (
                f"empty:{fingerprint_hasher.hexdigest()}"
                if unit_count == 0
                else fingerprint_hasher.hexdigest()
            )
            metadata_sha = _sha256_file(tmp_meta)
            faiss_sha: str | None = None
            if unit_count > 0:
                assert faiss_index is not None
                faiss.write_index(faiss_index, str(tmp_faiss))
                faiss_sha = _sha256_file(tmp_faiss)

            manifest = VectorIndexManifest(
                format_version=VECTOR_INDEX_FORMAT_VERSION,
                collection_id=collection_id,
                embedding_model=model_name,
                dimension=actual_dim,
                unit_count=unit_count,
                corpus_fingerprint=corpus_fp,
                created_at=now_iso,
                updated_at=now_iso,
                metadata_sha256=metadata_sha,
                faiss_sha256=faiss_sha,
            )
            tmp_manifest.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

            os.replace(tmp_meta, meta_path)
            if unit_count > 0:
                os.replace(tmp_faiss, faiss_path)
            elif faiss_path.exists():
                faiss_path.unlink()
            os.replace(tmp_manifest, manifest_path)

            built = cls(
                collection_id=collection_id,
                embedding_model=model_name,
                dimension=actual_dim,
                index_dir=index_dir,
                corpus_fingerprint=corpus_fp,
                created_at=now_iso,
                updated_at=now_iso,
                faiss_index=(faiss_index if unit_count > 0 else None),
            )
            built._disk_meta_path = meta_path
            built._disk_offsets = offsets
            built._doc_ids = doc_ids
            built._page_numbers = page_numbers
            built._source_types = source_types
            built._extraction_methods = extraction_methods
            built._chunk_identity = seen_chunks
            built._fingerprint_hasher = fingerprint_hasher
            return built
        finally:
            for tmp in (tmp_meta, tmp_faiss, tmp_manifest):
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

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
        """Incrementally append new chunks or rebuild when existing chunks changed or force_rebuild=True."""
        collection_id = reader.collection_id
        if force_rebuild or not cls.exists(config, collection_id):
            return await cls.build_from_reader(
                reader,
                embedding_service,
                config,
                batch_size=batch_size,
            )

        existing = cls.load(
            config,
            collection_id,
            expected_embedding_model=embedding_service.model_name,
            expected_dimension=embedding_service.expected_dimension,
        )

        # Lightweight streaming verification pass over live chunk identities & hashes (no chunk text kept).
        seen_live: dict[str, tuple[str, str, int, int]] = {}
        live_hasher = hashlib.sha256()
        live_count = 0
        has_new_chunks = False
        needs_full_rebuild = False

        for chunk in reader.iter_chunks():
            if chunk.collection_id != collection_id:
                raise ValueError(
                    f"Chunk {chunk.chunk_id} belongs to {chunk.collection_id!r}, expected {collection_id!r}."
                )
            t_hash = _sha256_text(chunk.text)
            sig = (t_hash, chunk.document_id, chunk.page_number, chunk.chunk_index)
            if chunk.chunk_id in seen_live:
                if seen_live[chunk.chunk_id] != sig:
                    needs_full_rebuild = True
                    break
                continue
            seen_live[chunk.chunk_id] = sig
            live_count += 1
            live_hasher.update(
                (
                    f"{chunk.chunk_id}\t{chunk.document_id}\t{chunk.page_number}\t"
                    f"{chunk.chunk_index}\t{t_hash}\n"
                ).encode("utf-8")
            )
            old_sig = existing._chunk_identity.get(chunk.chunk_id)
            if old_sig is None:
                has_new_chunks = True
            elif old_sig != sig:
                needs_full_rebuild = True
                break

        if not needs_full_rebuild and not set(existing._chunk_identity).issubset(seen_live):
            needs_full_rebuild = True

        if needs_full_rebuild:
            return await cls.build_from_reader(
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

        effective_batch = batch_size if batch_size is not None else config.embedding_batch_size
        partial_pages = _collect_partial_pages(reader)
        page_cache = _BoundedPageCache(reader)

        def _iter_new_chunks() -> Iterator[ChunkRecord]:
            streamed_new: set[str] = set()
            for chunk in reader.iter_chunks():
                if existing.has_chunk(chunk.chunk_id) or chunk.chunk_id in streamed_new:
                    continue
                streamed_new.add(chunk.chunk_id)
                yield chunk

        for new_batch in _batched(_iter_new_chunks(), effective_batch):
            emb_result = await embedding_service.embed_texts(
                [c.text for c in new_batch],
                collection_id=collection_id,
                operation="embeddings",
            )
            page_statuses: dict[tuple[str, int], Literal["processed", "failed", "missing"]] = {}
            ext_methods: dict[tuple[str, int], str | None] = {}
            for chunk in new_batch:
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
                new_batch,
                emb_result.vectors,
                page_statuses=page_statuses,
                extraction_methods=ext_methods,
                partial_pages=partial_pages,
            )

        existing._corpus_fingerprint = live_fingerprint
        existing.save()
        return existing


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
