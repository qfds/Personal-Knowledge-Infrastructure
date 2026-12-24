"""Qdrant vector index: points keyed by content_unit_id with evidence payload.

Stage 1 (S1-07/S1-16): one collection per index version,
``pki_chunks_bge_m3_{index_version}``. VectorIndex REQUIRES an explicit
index_version (no default, no KNOWBASE_COLLECTION env fallback). Deletes
are scoped (S1-16); sensitivity updates cover every collection that holds
the document's points. Retrieval only queries ``chunk_role='child'``.
"""
from __future__ import annotations
import os
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition,
    MatchValue, MatchAny, PayloadSchemaType, FilterSelector,
)

COLLECTION_PREFIX = "pki_chunks_bge_m3_"
PAYLOAD_INDEX_FIELDS = (
    "document_id", "sensitivity", "unit_type", "extension",
    "index_version", "attempt_id", "chunk_role",
)
_dim_fallback = 1024


def collection_name(index_version: str) -> str:
    """Collection name derived from the index version (S1-16)."""
    return f"{COLLECTION_PREFIX}{index_version}"


class VectorIndex:
    def __init__(self, index_version: str, url: str | None = None,
                 dimension: int | None = None):
        if not index_version:
            raise ValueError("VectorIndex requires an explicit index_version")
        self.index_version = index_version
        self.collection = collection_name(index_version)
        self.client = QdrantClient(url=url or os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333"))
        self.dimension = dimension or _dim_fallback
        self._ensure()

    def _ensure(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )
        # S1-07: read the existing payload schema first; create only the
        # indexes that are missing (no more repeated create calls).
        try:
            schema = self.client.get_collection(self.collection).payload_schema or {}
            existing = set(schema.keys())
        except Exception:
            existing = set()
        for field in PAYLOAD_INDEX_FIELDS:
            if field in existing:
                continue
            try:
                self.client.create_payload_index(
                    collection_name=self.collection,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

    def upsert(self, points: Iterable[PointStruct], batch_size: int = 64):
        pts = list(points)
        for i in range(0, len(pts), batch_size):
            self.client.upsert(collection_name=self.collection, points=pts[i:i + batch_size])

    def delete_by_filter(self, document_id: str, index_version: str | None = None,
                         attempt_id: str | None = None, version_id: str | None = None):
        """Scoped point delete (S1-16).

        At least one scope parameter is required; an unscoped call raises.
        Within one version collection the index_version filter is redundant
        (the collection IS the version scope) but is kept for explicitness.
        """
        if index_version is None and attempt_id is None and version_id is None:
            raise ValueError(
                "delete_by_filter requires at least one scope "
                "(index_version / attempt_id / version_id)")
        must = [FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))]
        if index_version is not None:
            must.append(FieldCondition(key="index_version", match=MatchValue(value=index_version)))
        if attempt_id is not None:
            must.append(FieldCondition(key="attempt_id", match=MatchValue(value=str(attempt_id))))
        if version_id is not None:
            must.append(FieldCondition(key="version_id", match=MatchValue(value=str(version_id))))
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(filter=Filter(must=must)),
        )

    def delete_document_everywhere(self, document_id: str):
        """Delete a document's points from EVERY known collection.

        Used only by the DELETE document API (the user's explicit full
        removal), never by ingest cleanup. Collections are discovered from
        the server (ground truth), filtered by the collection prefix.
        """
        for coll in self._all_collections():
            flt = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])
            self.client.delete(
                collection_name=coll,
                points_selector=FilterSelector(filter=flt),
            )

    def _all_collections(self) -> list[str]:
        try:
            names = [c.name for c in self.client.get_collections().collections]
        except Exception:
            names = [self.collection]
        out = [n for n in names if n.startswith(COLLECTION_PREFIX)]
        if self.collection not in out:
            out.append(self.collection)
        return sorted(out)

    def set_document_sensitivity(self, document_id: str, sensitivity: str):
        """Update sensitivity payload in EVERY collection holding the doc's points.

        S1-16: updating only the current collection would let the
        sensitivity revert after an index-version switch.
        """
        flt = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])
        for coll in self._all_collections():
            self.client.set_payload(
                collection_name=coll,
                payload={"sensitivity": sensitivity},
                points=flt,
            )

    def search(self, vector: list[float], top_k: int,
               sensitivity: str | list[str] | None = None,
               extension: str | None = None):
        # S1-16: retrieval only queries child chunks.
        must = [FieldCondition(key="chunk_role", match=MatchValue(value="child"))]
        if sensitivity:
            if isinstance(sensitivity, (list, tuple, set)):
                vals = list(sensitivity)
                if len(vals) == 1:
                    must.append(FieldCondition(key="sensitivity", match=MatchValue(value=vals[0])))
                elif vals:
                    must.append(FieldCondition(key="sensitivity", match=MatchAny(any=vals)))
            else:
                must.append(FieldCondition(key="sensitivity", match=MatchValue(value=sensitivity)))
        if extension:
            ext = extension.lower() if extension.startswith(".") else "." + extension.lower()
            must.append(FieldCondition(key="extension", match=MatchValue(value=ext)))
        flt = Filter(must=must) if must else None

        if hasattr(self.client, "query_points"):
            res = self.client.query_points(
                collection_name=self.collection,
                query=vector,
                limit=top_k,
                query_filter=flt,
                with_payload=True,
            )
            return res.points
        return self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=top_k,
            query_filter=flt,
            with_payload=True,
        )

    def count(self, document_id: str | None = None, index_version: str | None = None,
              attempt_id: str | None = None, version_id: str | None = None) -> int:
        """Filtered point count (S1-17 verification); no args = whole collection."""
        must = []
        if document_id is not None:
            must.append(FieldCondition(key="document_id", match=MatchValue(value=str(document_id))))
        if index_version is not None:
            must.append(FieldCondition(key="index_version", match=MatchValue(value=index_version)))
        if attempt_id is not None:
            must.append(FieldCondition(key="attempt_id", match=MatchValue(value=str(attempt_id))))
        if version_id is not None:
            must.append(FieldCondition(key="version_id", match=MatchValue(value=str(version_id))))
        flt = Filter(must=must) if must else None
        return self.client.count(
            collection_name=self.collection, count_filter=flt, exact=True).count

    def reset(self, dimension: int | None = None):
        """Delete and recreate THIS version's collection. No caller uses it
        in the app; it exists for tests/scripts. Never call it on a live
        collection without a fresh backup."""
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        if dimension:
            self.dimension = dimension
        self._ensure()
