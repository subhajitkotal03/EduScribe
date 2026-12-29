"""Stage 6: Cross-lingual (English & Bengali) FAISS semantic search index."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import faiss
import numpy as np

from eduscribe.schemas import LectureChunk, SearchHit
from eduscribe.storage import atomic_write_json, read_json
from eduscribe.vram import managed_gpu_stage

logger = logging.getLogger(__name__)
try:
    faiss.omp_set_num_threads(max(2, min(8, (os.cpu_count() or 4) // 2)))
except Exception:
    pass


def build_and_save_faiss_index(
    chunks: list[LectureChunk],
    embeddings: np.ndarray,
    index_dir: Path,
    lecture_id: str,
    lecture_title: str = "",
) -> Path:
    """Build exact cosine-similarity FAISS IndexFlatIP and persist metadata."""
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "faiss.index"
    meta_path = index_dir / "index_metadata.json"

    if len(chunks) == 0 or embeddings.size == 0:
        faiss.write_index(faiss.IndexFlatIP(384), str(index_path))
        atomic_write_json(meta_path, [])
        return index_path

    vecs = np.asarray(embeddings, dtype=np.float32).copy()
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(index_path))

    meta = [
        {
            "lecture_id": lecture_id,
            "lecture_title": lecture_title,
            "chunk_id": c.chunk_id,
            "chapter_id": c.chapter_id,
            "start": c.start,
            "end": c.end,
            "text_en": c.text,
            "text_bn": c.text_bn,
        }
        for c in chunks
    ]
    atomic_write_json(meta_path, meta)
    logger.info("Saved FAISS index (%d vectors, dim=%d) -> %s", index.ntotal, vecs.shape[1], index_path)
    return index_path


def _keyword_boost(query: str, text_en: str, text_bn: str | None) -> float:
    q_tokens = set(re.findall(r"[A-Za-z0-9\u0980-\u09FF]{2,}", query.lower()))
    if not q_tokens:
        return 0.0
    haystack = (text_en + " " + (text_bn or "")).lower()
    hits = sum(1 for t in q_tokens if t in haystack)
    return min(0.12, 0.04 * hits)


def encode_query(
    query: str,
    model_name: str = "intfloat/multilingual-e5-small",
    device: str = "cpu",
    model=None,
) -> np.ndarray:
    """Encode a search query (English or Bengali) using E5 'query:' prefix."""
    from eduscribe.hub import load_sentence_transformer_fast

    if model is not None:
        return model.encode(
            [f"query: {query.strip()}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    loaded = load_sentence_transformer_fast(model_name, device=device)
    try:
        return loaded.encode(
            [f"query: {query.strip()}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
    finally:
        del loaded


def search_index_dir(
    index_dir: Path,
    query: str,
    query_vector: np.ndarray,
    top_k: int = 5,
    hybrid_boost: bool = True,
) -> list[SearchHit]:
    """Search a single lecture FAISS index using a precomputed query vector."""
    index_path = index_dir / "faiss.index"
    meta_path = index_dir / "index_metadata.json"
    if not index_path.exists() or not meta_path.exists():
        return []

    index = faiss.read_index(str(index_path))
    metadata = read_json(meta_path)
    if index.ntotal == 0 or not metadata:
        return []

    qvec = np.asarray(query_vector, dtype=np.float32).reshape(1, -1).copy()
    faiss.normalize_L2(qvec)
    k = min(max(top_k * 2, top_k), index.ntotal)
    scores, indices = index.search(qvec, k)

    hits: list[SearchHit] = []
    for raw_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(metadata):
            continue
        item = metadata[idx]
        score = float(raw_score)
        if hybrid_boost:
            score = min(1.0, score + _keyword_boost(query, item.get("text_en", ""), item.get("text_bn")))
        hits.append(
            SearchHit(
                lecture_id=item["lecture_id"],
                lecture_title=item.get("lecture_title", ""),
                chunk_id=item["chunk_id"],
                chapter_id=item["chapter_id"],
                start=item["start"],
                end=item["end"],
                score=round(score, 4),
                text_en=item["text_en"],
                text_bn=item.get("text_bn"),
            )
        )
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]


def search_multiple_lectures(
    index_dirs: list[Path],
    query: str,
    query_vector: np.ndarray,
    top_k: int = 8,
) -> list[SearchHit]:
    """Search across multiple lecture FAISS indexes and merge top-K hits."""
    all_hits: list[SearchHit] = []
    for d in index_dirs:
        all_hits.extend(search_index_dir(d, query, query_vector, top_k=top_k))
    all_hits.sort(key=lambda h: h.score, reverse=True)
    return all_hits[:top_k]