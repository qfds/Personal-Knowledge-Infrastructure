"""Local BGE-M3 embedding + bge-reranker-v2-m3, lazy-loaded.

The design document requires BGE-M3 (1024-dim, multilingual) and the
bge-reranker-v2-m3 Cross-Encoder. Both run on CPU on this machine.
Model loading is lazy so the API can boot before the model files are cached.
"""
from __future__ import annotations
import hashlib
import threading
from collections import OrderedDict
from typing import Iterable

from ..config import load_config


class Embedder:
    _instance: "Embedder | None" = None
    _lock = threading.Lock()

    def __init__(self):
        cfg = load_config().get("embedding", {})
        self.model_name = cfg.get("model_name", "BAAI/bge-m3")
        self.device = cfg.get("device", "cpu")
        self.dimension = int(cfg.get("dimension", 1024))
        self.batch_size = int(cfg.get("batch_size", 8))
        self._model = None

    @classmethod
    def instance(cls) -> "Embedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def ready(self) -> bool:
        return self._model is not None

    _encode_sem = threading.Semaphore(1)

    def encode(self, texts: Iterable[str], *, ingest: bool = False) -> list[list[float]]:
        texts = list(texts)
        # S1-01: no fake-vector branch. A model load failure raises here so
        # ingest fails loudly instead of indexing meaningless vectors.
        # M4-P: length-sorted batching (encode sorted, restore order);
        # ingest encodes serialize on a semaphore so parallel parse
        # workers never run two CPU encodes at once. Query encode is
        # not gated (QA priority).
        model = self._load()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        if ingest:
            with self._encode_sem:
                vecs = model.encode(sorted_texts, batch_size=self.batch_size,
                                    normalize_embeddings=True,
                                    show_progress_bar=False)
        else:
            vecs = model.encode(sorted_texts, batch_size=self.batch_size,
                                normalize_embeddings=True,
                                show_progress_bar=False)
        out: list = [None] * len(texts)
        for pos, idx in enumerate(order):
            out[idx] = vecs[pos].tolist()
        return out

    _query_cache: "OrderedDict[str, list[float]]" = OrderedDict()
    _query_cache_lock = threading.Lock()

    def encode_query(self, text: str) -> list[float]:
        # Exact-repeat questions (re-ask, replay, quick+deep same
        # question) skip the CPU encode.  Key is the exact text; the
        # embedding model is fixed per process.
        with self._query_cache_lock:
            hit = self._query_cache.get(text)
            if hit is not None:
                self._query_cache.move_to_end(text)
                return list(hit)
        vec = self.encode([text])[0]
        with self._query_cache_lock:
            self._query_cache[text] = list(vec)
            while len(self._query_cache) > 128:
                self._query_cache.popitem(last=False)
        return vec


class Reranker:
    _instance: "Reranker | None" = None
    _lock = threading.Lock()

    def __init__(self):
        cfg = load_config().get("reranker", {})
        self.model_name = cfg.get("model_name", "BAAI/bge-reranker-v2-m3")
        self.device = cfg.get("device", "cpu")
        self.enabled = bool(cfg.get("enabled", True))
        self._model = None

    @classmethod
    def instance(cls) -> "Reranker":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _load(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    @property
    def ready(self) -> bool:
        return self._model is not None

    _score_cache: "OrderedDict[str, float]" = OrderedDict()
    _score_cache_lock = threading.Lock()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not self.enabled or not passages:
            return [0.0] * len(passages)
        # S1-02: no Jaccard/lexical-overlap branch. A model load failure
        # raises here so retrieval fails loudly instead of fake reranking.
        # Exact (query, passage) score cache: re-asking the same
        # question (quick then deep, replay, retry after disconnect)
        # reuses scores instead of re-running the CPU cross-encoder,
        # which is the dominant query cost.  Passage text is hashed,
        # so changed content is a different key; scores are identical
        # to recomputation (same model, same input).
        keys = [hashlib.sha256(
                    (self.model_name + "\x00" + query + "\x00" + p)
                    .encode("utf-8")).hexdigest() for p in passages]
        out: list = [None] * len(passages)
        miss_idx = []
        with self._score_cache_lock:
            for i, k in enumerate(keys):
                v = self._score_cache.get(k)
                if v is None:
                    miss_idx.append(i)
                else:
                    self._score_cache.move_to_end(k)
                    out[i] = v
        if miss_idx:
            model = self._load()
            pairs = [[query, passages[i]] for i in miss_idx]
            # Cap token length: BGE-M3 reranker defaults to 8192 tokens,
            # far more than needed for 400-800 token chunks and makes
            # CPU inference very slow. 512 keeps full signal for our
            # chunks at ~1/3 the latency.
            scores = model.predict(pairs, batch_size=8, max_length=512)
            with self._score_cache_lock:
                for i, s in zip(miss_idx, scores):
                    out[i] = float(s)
                    self._score_cache[keys[i]] = float(s)
                while len(self._score_cache) > 2048:
                    self._score_cache.popitem(last=False)
        return out
