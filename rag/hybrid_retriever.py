"""
rag/hybrid_retriever.py

Hybrid BM25 + FAISS retriever with Reciprocal Rank Fusion (RRF).

Key change from original:
  - Embeddings are cached to disk (.npy file) so the OpenRouter API
    is called only once per unique PDF, not on every Streamlit rerun.
  - Batch embedding is split into chunks of EMBED_BATCH_SIZE to stay
    within OpenRouter free-tier rate limits.
  - Exponential backoff on 429 responses.
"""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import requests
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

_OPENROUTER_KEY  = os.environ["OPENROUTER_API_KEY"]
_EMBED_MODEL     = os.getenv("OPENROUTER_EMBED_MODEL",
                             "nvidia/nemotron-3.5-embed-1b:free")
_EMBED_DIM       = 2048
_EMBED_URL       = "https://openrouter.ai/api/v1/embeddings"
_RRF_K           = 60

# Split embed calls into batches this large to avoid 429s on free tier.
# 20 is conservative — increase to 50 if your account allows it.
EMBED_BATCH_SIZE = 10

# Retry settings for 429 / transient errors
_MAX_RETRIES     = 5
_RETRY_BASE_SECS = 2.0   # exponential backoff base


def _embed_batch(texts: list[str]) -> np.ndarray:
    """
    Embed one batch of texts with retry on 429.
    Returns float32 array of shape (len(texts), _EMBED_DIM), L2-normalised.
    """
    for attempt in range(_MAX_RETRIES):
        resp = requests.post(
            _EMBED_URL,
            headers={
                "Authorization": f"Bearer {_OPENROUTER_KEY}",
                "Content-Type":  "application/json",
            },
            json={"model": _EMBED_MODEL, "input": texts},
            timeout=90,
        )

        if resp.status_code == 429:
            wait = _RETRY_BASE_SECS * (2 ** attempt)
            print(f"[retriever] 429 rate limit — waiting {wait:.0f}s "
                  f"(attempt {attempt+1}/{_MAX_RETRIES})")
            time.sleep(wait)
            continue

        if resp.status_code == 404:
            raise RuntimeError(
                "OpenRouter 404 for the embedding model. "
                "Go to openrouter.ai → Settings → Privacy and allow "
                "providers to train on prompts."
            )

        resp.raise_for_status()

        data = resp.json()["data"]
        data.sort(key=lambda x: x["index"])
        vectors = np.array([d["embedding"] for d in data], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vectors / norms

    raise RuntimeError(
        f"OpenRouter embedding failed after {_MAX_RETRIES} retries (all 429). "
        "Wait a minute and try again, or reduce EMBED_BATCH_SIZE in hybrid_retriever.py."
    )


def _embed(texts: list[str]) -> np.ndarray:
    """
    Embed all texts in batches of EMBED_BATCH_SIZE.
    Prints progress so you can see it working during the initial build.
    """
    if not texts:
        return np.zeros((0, _EMBED_DIM), dtype=np.float32)

    all_vecs: list[np.ndarray] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start: start + EMBED_BATCH_SIZE]
        end   = min(start + EMBED_BATCH_SIZE, len(texts))
        print(f"[retriever] Embedding chunks {start+1}–{end} of {len(texts)}...")
        vecs = _embed_batch(batch)
        all_vecs.append(vecs)
        # Brief pause between batches to stay under rate limit
        if end < len(texts):
            time.sleep(1.0)

    return np.vstack(all_vecs)


def _cache_path(chunks: list[dict]) -> Path:
    """
    Derive a cache file path from a fingerprint of the chunk texts.
    If the PDF changes (different chunks), the fingerprint changes and
    the cache is ignored.
    """
    # Hash the concatenated chunk texts — fast and stable
    fingerprint = hashlib.md5(
        "".join(c["text"] for c in chunks).encode()
    ).hexdigest()[:12]
    cache_dir = Path("data/.cache")
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"embeddings_{fingerprint}.npy"


class HybridRetriever:
    """
    Indexes chunk dicts and retrieves top-k by BM25 + dense RRF fusion.

    On first use: calls OpenRouter to embed all chunks, caches to disk.
    On subsequent uses: loads cached vectors from disk (instant, no API call).
    """

    def __init__(self, chunks: list[dict]) -> None:
        """Build BM25 and FAISS indexes from chunks."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        # ── BM25 index ───────────────────────────────────────────────
        tokenised  = [t.lower().split() for t in texts]
        self.bm25  = BM25Okapi(tokenised)

        # ── Dense vector index — NumPy-based ──────────────────────────
        cache = _cache_path(chunks)

        if cache.exists():
            print(f"[retriever] Loading cached embeddings from {cache}")
            embeddings = np.load(str(cache))
        else:
            print(f"[retriever] No cache found — embedding {len(texts)} chunks "
                  f"in batches of {EMBED_BATCH_SIZE}...")
            embeddings = _embed(texts)
            np.save(str(cache), embeddings)
            print(f"[retriever] Embeddings cached to {cache}")

        # Validate embedding dimensions
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2 or embeddings.shape != (len(texts), _EMBED_DIM):
            raise ValueError(
                f"Invalid embedding shape: {embeddings.shape}. "
                f"Expected ({len(texts)}, {_EMBED_DIM})."
            )

        # Normalize vectors for cosine similarity using dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-12)

        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        print(
            f"[retriever] NumPy vector index ready — "
            f"{len(self.embeddings)} vectors, dim={self.embeddings.shape[1]}"
        )

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """Return top-k chunks by RRF fusion of BM25 and dense rankings."""
        n = len(self.chunks)
        if n == 0:
            return []

        # BM25 ranking
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_ranks  = np.argsort(bm25_scores)[::-1]

        # Dense ranking — NumPy cosine similarity
        q_emb = _embed_batch([query])[0]  # shape: (_EMBED_DIM,)

        # Dot product of normalized vectors = cosine similarity
        dense_scores = self.embeddings @ q_emb

        # Rank all chunks by descending similarity
        dense_ranks = np.argsort(dense_scores)[::-1]

        # RRF fusion
        scores: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (_RRF_K + rank + 1)
        for rank, idx in enumerate(dense_ranks):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (_RRF_K + rank + 1)

        top_indices = sorted(scores, key=scores.__getitem__, reverse=True)[:k]
        return [
            {"chunk": self.chunks[i], "rrf_score": round(scores[i], 6)}
            for i in top_indices
        ]


def build_query(equipment_hint: str = "", loop_number: str = "",
                variable: str = "", extra: str = "") -> str:
    """Construct a retrieval query for a PI tag lookup."""
    parts = [p for p in [equipment_hint, loop_number, variable,
                         "instrument loop", extra] if p]
    return " ".join(parts)