"""Qdrant vector index: points keyed by content_unit_id with evidence payload."""
from __future__ import annotations
import os
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct, Filter, FieldCondition,
    MatchValue, MatchAny, PayloadSchemaType, FilterSelector,
)

COLLECTION = os.getenv("KNOWBASE_COLLECTION", "pki_chunks_bge_m3_v1")
_dim_fallback = 1024


class VectorIndex:
    def __init__(self, url: str | None = None, dimension: int | None = None):
        self.client = QdrantClient(url=url or os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333"))
        self.dimension = dimension or _dim_fallback
        self._ensure()

    def _ensure(self):
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )
        # Ensure payload indexes exist for fast deletion and sensitivity filtering at scale
        for field in ("document_id", "sensitivity", "unit_type", "extension"):
            try:
                self.client.create_payload_index(
                    collection_name=COLLECTION,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

    def upsert(self, points: Iterable[PointStruct], batch_size: int = 64):
        pts = list(points)
        for i in range(0, len(pts), batch_size):
            self.client.upsert(collection_name=COLLECTION, points=pts[i:i + batch_size])

    def delete_by_document(self, document_id: str):
        """Remove all vector points belonging to a document before re-indexing or deletion."""
        flt = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])
        self.client.delete(
            collection_name=COLLECTION,
            points_selector=FilterSelector(filter=flt),
        )

    def set_document_sensitivity(self, document_id: str, sensitivity: str):
        """Update sensitivity payload on existing vectors without re-embedding."""
        flt = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=str(document_id)))])
        self.client.set_payload(
            collection_name=COLLECTION,
            payload={"sensitivity": sensitivity},
            points=flt,
        )

    def search(self, vector: list[float], top_k: int,
               sensitivity: str | list[str] | None = None,
               extension: str | None = None):
        must = []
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
                collection_name=COLLECTION,
                query=vector,
                limit=top_k,
                query_filter=flt,
                with_payload=True,
            )
            return res.points
        return self.client.search(
            collection_name=COLLECTION,
            query_vector=vector,
            limit=top_k,
            query_filter=flt,
            with_payload=True,
        )

    def count(self) -> int:
        return self.client.count(collection_name=COLLECTION, exact=True).count

    def reset(self, dimension: int | None = None):
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        if dimension:
            self.dimension = dimension
        self._ensure()
