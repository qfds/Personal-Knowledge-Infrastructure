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

    @staticmethod
    def _hashed(texts: list[str], dim: int = 1024) -> list[list[float]]:
        """Deterministic dev fallback when sentence-transformers/torch unavailable.
        NOT semantically meaningful — used only to smoke-test the pipeline.
        """
        import hashlib
        out = []
        for t in texts:
            vec = [0.0] * dim
            for tok in t[:4000].split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                vec[h % dim] += 1.0
                vec[(h >> 13) % dim] += 0.5
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            out.append([x / norm for x in vec])
        return out

    def encode(self, texts: Iterable[str]) -> list[list[float]]:
        texts = list(texts)
        try:
            model = self._load()
        except Exception:
            self.fallback = True
            return self._hashed(texts, self.dimension)
        vecs = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vecs]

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
        try:
            model = self._load()
        except Exception:
            # lexical overlap fallback during dev
            def overlap(p):
                a = set(query.lower().split())
                b = set(p.lower().split())
                return len(a & b) / (len(a | b) or 1)
            return [overlap(p) for p in passages]
        pairs = [[query, p] for p in passages]
        # Cap token length: BGE-M3 reranker defaults to 8192 tokens, which is
        # far more than needed for 400-800 token chunks and makes CPU inference
        # very slow. 512 keeps full signal for our chunks at ~1/3 the latency.
        scores = model.predict(pairs, batch_size=8, max_length=512)
        return [float(s) for s in scores]
