"""
rag/hybrid_retriever.py

Hybrid BM25 + FAISS retriever with Reciprocal Rank Fusion (RRF).

Why hybrid (not pure vector):
  E-101A and E-101B are semantically identical to an embedding model —
  both are "heat exchanger crude preheat". BM25 exact-token match on
  the identifier breaks the tie. RRF fuses both rankings without
  needing a tuned weighting coefficient.

Index is built once at startup and held in memory (~10 MB for 30 chunks
at 2048 dimensions). No persistence needed for a 25-tag demo.
"""

import os
import numpy as np
import faiss
import requests
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()

_OPENROUTER_KEY   = os.environ["OPENROUTER_API_KEY"]
_EMBED_MODEL      = os.getenv("OPENROUTER_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b:free")
_EMBED_DIM        = 2048   # Nemotron-3.5-Embed-1B output dimension
_EMBED_URL        = "https://openrouter.ai/api/v1/embeddings"
_RRF_K            = 60     # standard RRF constant; no need to tune


def _embed(texts: list[str]) -> np.ndarray:
    """
    Fetch embeddings from OpenRouter in a single batch call.
    Returns float32 array of shape (len(texts), _EMBED_DIM), L2-normalised.

    One network call regardless of batch size — keep chunks small enough
    that the whole PDF fits in one request (~30 chunks is fine).
    """
    if not texts:
        return np.zeros((0, _EMBED_DIM), dtype=np.float32)

    resp = requests.post(
        _EMBED_URL,
        headers={
            "Authorization": f"Bearer {_OPENROUTER_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": _EMBED_MODEL, "input": texts},
        timeout=60,
    )

    # Surface the error clearly — a 404 usually means OpenRouter privacy
    # settings are blocking the free model. See Pre-Build Step 8.
    if resp.status_code == 404:
        raise RuntimeError(
            "OpenRouter returned 404 for the embedding model. "
            "Go to openrouter.ai → Settings → Privacy and allow providers "
            "to train on prompts, or switch to a paid embedding model."
        )
    resp.raise_for_status()

    data = resp.json()["data"]
    # data is a list of {"index": i, "embedding": [...]} objects
    # Sort by index to guarantee order matches input
    data.sort(key=lambda x: x["index"])
    vectors = np.array([d["embedding"] for d in data], dtype=np.float32)

    # L2-normalise for IndexFlatIP (inner product == cosine similarity when normalised)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)   # avoid divide-by-zero
    return vectors / norms


class HybridRetriever:
    """
    Indexes a list of chunk dicts and retrieves the top-k most relevant
    chunks for a query using BM25 + dense embeddings fused with RRF.

    Usage:
        from ingestion.datasheet_parser import parse_datasheet
        from rag.hybrid_retriever import HybridRetriever

        chunks = parse_datasheet("data/equipment_datasheets.pdf")
        retriever = HybridRetriever(chunks)
        results = retriever.retrieve("E-101A temperature loop 401", k=3)
    """

    def __init__(self, chunks: list[dict]) -> None:
        """
        Build BM25 and FAISS indexes from chunks.
        Makes one batch embedding API call for all chunk texts.

        Args:
            chunks: List of dicts with at minimum a "text" key.
                    Produced by ingestion.datasheet_parser.parse_datasheet().
        """
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        # ── BM25 index ───────────────────────────────────────────────────
        # Lowercase + whitespace tokenisation is sufficient for engineering
        # identifiers. Stemming would corrupt "E-101A" → don't use it.
        tokenised = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(tokenised)

        # ── FAISS index ──────────────────────────────────────────────────
        # IndexFlatIP: exact inner product search (cosine after normalisation).
        # For 30 chunks, brute-force is faster than any approximate index.
        print(f"[retriever] Embedding {len(texts)} chunks via OpenRouter...")
        embeddings = _embed(texts)
        self.index = faiss.IndexFlatIP(_EMBED_DIM)
        self.index.add(embeddings)
        print(f"[retriever] Index built — {self.index.ntotal} vectors, dim={_EMBED_DIM}")

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        """
        Return the top-k chunks most relevant to query, using RRF fusion.

        Args:
            query: Free-text query. For tag lookups, build it as:
                   f"{equipment_hint} {loop_number} {variable} instrument loop"
                   e.g. "E-101A 401 temperature instrument loop"
            k:     Number of results to return.

        Returns:
            List of dicts: [{"chunk": {...}, "rrf_score": float}, ...]
            Sorted by rrf_score descending (best match first).
        """
        n = len(self.chunks)
        if n == 0:
            return []

        # ── BM25 ranking ─────────────────────────────────────────────────
        bm25_scores = self.bm25.get_scores(query.lower().split())
        # argsort ascending → reverse for descending rank
        bm25_ranks = np.argsort(bm25_scores)[::-1]

        # ── Dense ranking ─────────────────────────────────────────────────
        q_emb = _embed([query])    # shape (1, _EMBED_DIM)
        # Search all n chunks — we need full ranking for RRF, not just top-k
        _, dense_indices = self.index.search(q_emb, n)
        dense_ranks = dense_indices[0]   # shape (n,)

        # ── RRF fusion ───────────────────────────────────────────────────
        # Score each chunk as sum of 1/(rrf_k + rank + 1) from both lists.
        # rank is 0-indexed so rank=0 is the best.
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
    """
    Construct a retrieval query for a PI tag lookup.
    Always include the equipment ID explicitly — this is what makes BM25
    distinguish E-101A from E-101B.

    Args:
        equipment_hint: e.g. "E-101A" (from tag metadata or instrument index)
        loop_number:    e.g. "401"
        variable:       e.g. "temperature"
        extra:          any additional terms

    Returns:
        e.g. "E-101A 401 temperature instrument loop"
    """
    parts = [p for p in [equipment_hint, loop_number, variable, "instrument loop", extra] if p]
    return " ".join(parts)