"""Unified retrieval abstraction supporting BM25, Dense (all-MiniLM-L6-v2), and Hybrid (RRF).

Allows controlled cross-retriever comparisons over identical memory stores without
changing any method's memory organization or prompting logic.
"""
import os
import numpy as np
from bm25 import BM25

_MODEL = None
_MODEL_NAME = os.environ.get("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_LOCAL_ONLY = os.environ.get("DENSE_LOCAL_ONLY", "false").lower() in ("1", "true", "yes")


def get_encoder():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(_MODEL_NAME, local_files_only=_LOCAL_ONLY)
    return _MODEL


def encode_texts(texts, batch_size=64):
    if not texts:
        return np.zeros((0, 384), dtype=np.float16)
    m = get_encoder()
    embs = m.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                    show_progress_bar=False)
    return np.asarray(embs, dtype=np.float16)


class DenseIndex:
    def __init__(self, docs):
        self.docs = list(docs)
        self.embs = encode_texts(self.docs)

    def scores(self, query):
        if not self.docs:
            return []
        q = encode_texts([query])[0].astype(np.float32)
        sims = self.embs.astype(np.float32) @ q
        return [float(max(0.0, s)) for s in sims]

    def topk(self, query, k):
        s = self.scores(query)
        idx = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [(i, s[i]) for i in idx if s[i] > 0.0]


class HybridIndex:
    """Reciprocal Rank Fusion (RRF) over Okapi BM25 and Dense embeddings."""
    def __init__(self, docs, bm25_obj=None, dense_obj=None, rrf_k=60):
        self.docs = list(docs)
        self.bm25 = bm25_obj if bm25_obj is not None else BM25(self.docs)
        self.dense = dense_obj if dense_obj is not None else DenseIndex(self.docs)
        self.rrf_k = rrf_k

    def scores(self, query):
        N = len(self.docs)
        if N == 0:
            return []
        bs = self.bm25.scores(query)
        ds = self.dense.scores(query)
        b_order = sorted([i for i, v in enumerate(bs) if v > 0], key=lambda i: -bs[i])
        d_order = sorted([i for i, v in enumerate(ds) if v > 0.10], key=lambda i: -ds[i])
        out = [0.0] * N
        for rank, i in enumerate(b_order):
            out[i] += 1.0 / (self.rrf_k + rank + 1)
        for rank, i in enumerate(d_order):
            out[i] += 1.0 / (self.rrf_k + rank + 1)
        return out

    def topk(self, query, k):
        s = self.scores(query)
        idx = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [(i, s[i]) for i in idx if s[i] > 0.0]


def make_index(docs, mode="bm25"):
    if not docs:
        return None
    if mode == "bm25":
        return BM25(docs)
    if mode == "dense":
        return DenseIndex(docs)
    if mode == "hybrid":
        return HybridIndex(docs)
    raise ValueError(f"Unknown retriever mode: {mode}")


def wrap_existing_index(bm25_obj, mode="bm25", cache_dict=None, cache_key="idx"):
    """Attach dense/hybrid wrapper onto a pre-built BM25 index without rebuilding LLM memory."""
    if bm25_obj is None:
        return None
    if mode == "bm25":
        return bm25_obj
    if cache_dict is not None and cache_key in cache_dict:
        return cache_dict[cache_key]
    docs = bm25_obj.docs
    if mode == "dense":
        obj = DenseIndex(docs)
    elif mode == "hybrid":
        obj = HybridIndex(docs, bm25_obj=bm25_obj)
    else:
        raise ValueError(f"Unknown retriever mode: {mode}")
    if cache_dict is not None:
        cache_dict[cache_key] = obj
    return obj
