"""Local BGE-M3 embedding + bge-reranker-v2-m3, lazy-loaded.

The design document requires BGE-M3 (1024-dim, multilingual) and the
bge-reranker-v2-m3 Cross-Encoder. Both run on CPU on this machine.
Model loading is lazy so the API can boot before the model files are cached.
"""
from __future__ import annotations
import threading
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

    def encode_query(self, text: str) -> list[float]:
        return self.encode([text])[0]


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

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not self.enabled or not passages:
            return [0.0] * len(passages)
        # S1-02: no Jaccard/lexical-overlap branch. A model load failure
        # raises here so retrieval fails loudly instead of fake reranking.
        model = self._load()
        pairs = [[query, p] for p in passages]
        # Cap token length: BGE-M3 reranker defaults to 8192 tokens, which is
        # far more than needed for 400-800 token chunks and makes CPU inference
        # very slow. 512 keeps full signal for our chunks at ~1/3 the latency.
        scores = model.predict(pairs, batch_size=8, max_length=512)
        return [float(s) for s in scores]
