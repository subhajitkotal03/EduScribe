"""Stage 2: Semantic chunking and TextTiling-style topic boundary detection."""

from __future__ import annotations

import logging
import re
from typing import Callable

import numpy as np

from eduscribe.schemas import LectureChunk, TranscriptSegment
from eduscribe.vram import managed_gpu_stage

logger = logging.getLogger(__name__)


def build_chunks(
    segments: list[TranscriptSegment],
    target_words: int = 140,
    overlap_words: int = 30,
) -> list[LectureChunk]:
    """Group timestamped transcript segments into overlapping semantic chunks."""
    if not segments:
        return []

    chunks: list[LectureChunk] = []
    window: list[TranscriptSegment] = []
    window_words = 0
    chunk_id = 0

    for seg in segments:
        window.append(seg)
        window_words += len(seg.text.split())

        if window_words >= target_words:
            text = " ".join(s.text for s in window).strip()
            chunks.append(
                LectureChunk(
                    chunk_id=chunk_id,
                    chapter_id=0,
                    start=window[0].start,
                    end=window[-1].end,
                    text=text,
                )
            )
            chunk_id += 1

            retained: list[TranscriptSegment] = []
            retained_words = 0
            for prev in reversed(window):
                pw = len(prev.text.split())
                if retained and retained_words + pw > overlap_words:
                    break
                retained.insert(0, prev)
                retained_words += pw
            if len(retained) == len(window):
                retained = []
                retained_words = 0
            window = retained
            window_words = retained_words

    if window:
        text = " ".join(s.text for s in window).strip()
        if not chunks or text != chunks[-1].text:
            chunks.append(
                LectureChunk(
                    chunk_id=chunk_id,
                    chapter_id=0,
                    start=window[0].start,
                    end=window[-1].end,
                    text=text,
                )
            )
    return chunks


def detect_chapter_boundaries_from_embeddings(
    chunks: list[LectureChunk],
    embeddings: np.ndarray,
    min_chapter_seconds: float = 120.0,
    max_chapter_seconds: float = 720.0,
    z_threshold: float = 0.65,
) -> list[int]:
    """Return sorted chunk indices where new chapters start."""
    n = len(chunks)
    if n <= 2:
        return [0]

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_emb = embeddings / norms
    sims = np.sum(norm_emb[:-1] * norm_emb[1:], axis=1)

    if len(sims) >= 3:
        kernel = np.array([0.25, 0.5, 0.25])
        padded = np.pad(sims, (1, 1), mode="edge")
        smoothed = np.convolve(padded, kernel, mode="valid")
    else:
        smoothed = sims

    mean_sim = float(np.mean(smoothed))
    std_sim = float(np.std(smoothed)) + 1e-6
    cutoff = mean_sim - z_threshold * std_sim

    boundaries = [0]
    last_start = chunks[0].start

    for i in range(1, n):
        elapsed = chunks[i].start - last_start
        sim_val = float(smoothed[i - 1])
        is_local_min = (
            (i - 1 == 0 or sim_val <= float(smoothed[i - 2]))
            and (i - 1 == len(smoothed) - 1 or sim_val <= float(smoothed[i]))
        )
        should_split = (
            (elapsed >= min_chapter_seconds and sim_val <= cutoff and is_local_min)
            or elapsed >= max_chapter_seconds
        )
        remaining = chunks[-1].end - chunks[i].start
        if should_split and remaining >= 45.0:
            boundaries.append(i)
            last_start = chunks[i].start
    return boundaries


def assign_chapters(
    segments: list[TranscriptSegment],
    chunks: list[LectureChunk],
    boundaries: list[int],
) -> list[tuple[int, float, float]]:
    """Assign chapter_id to chunks and segments; return (chapter_id, start, end) spans."""
    if not chunks:
        return []
    chapter_spans: list[tuple[int, float, float]] = []
    for chap_idx, start_chunk_i in enumerate(boundaries):
        end_chunk_i = boundaries[chap_idx + 1] if chap_idx + 1 < len(boundaries) else len(chunks)
        for ci in range(start_chunk_i, end_chunk_i):
            chunks[ci].chapter_id = chap_idx
        chapter_spans.append((chap_idx, chunks[start_chunk_i].start, chunks[end_chunk_i - 1].end))

    for seg in segments:
        mid = 0.5 * (seg.start + seg.end)
        assigned = chapter_spans[-1][0]
        for chap_idx, _, c_end in chapter_spans:
            if mid <= c_end + 0.01:
                assigned = chap_idx
                break
        seg.chapter_id = assigned
    return chapter_spans


def extract_key_terms(text: str, top_k: int = 6) -> list[str]:
    """Extract high-signal technical/domain terms using TF-IDF heuristics."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
    if len(sentences) < 2:
        words = re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{3,}\b", text)
        seen: list[str] = []
        for w in words:
            if w.lower() not in {s.lower() for s in seen}:
                seen.append(w)
            if len(seen) >= top_k:
                break
        return seen

    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9\-]{2,}\b",
        )
        mat = vec.fit_transform(sentences)
        scores = np.asarray(mat.mean(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        # Favor informative multi-word technical phrases (e.g. "gradient descent", "learning rate")
        weighted = [
            (term, float(sc) * (1.6 if " " in term else 1.0))
            for term, sc in zip(terms, scores)
        ]
        ranked = sorted(weighted, key=lambda x: x[1], reverse=True)
        chosen: list[str] = []
        for term, _ in ranked:
            # Skip unigram if a bigram containing it is already chosen
            if any(term in c.lower() for c in chosen):
                continue
            # If this bigram subsumes an earlier unigram, keep the bigram instead
            chosen = [c for c in chosen if c.lower() not in term]
            label = term.title() if len(term) > 3 else term.upper()
            chosen.append(label)
            if len(chosen) >= top_k:
                break
        return chosen
    except Exception:
        return []


def segment_and_embed_chunks(
    segments: list[TranscriptSegment],
    embedding_model_name: str = "intfloat/multilingual-e5-small",
    device: str = "cuda",
    target_words: int = 140,
    overlap_words: int = 30,
    min_chapter_seconds: float = 120.0,
    max_chapter_seconds: float = 720.0,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[LectureChunk], np.ndarray, list[tuple[int, float, float]], float]:
    """Chunk transcript, compute E5 embeddings, and segment into topic chapters."""
    from eduscribe.hub import load_sentence_transformer_fast

    if progress_cb:
        progress_cb(0.1, "Building overlapping transcript chunks...")
    chunks = build_chunks(segments, target_words=target_words, overlap_words=overlap_words)
    if not chunks:
        return [], np.zeros((0, 384), dtype=np.float32), [], 0.0

    with managed_gpu_stage("segment_embed") as metrics:
        if progress_cb:
            progress_cb(0.25, "Analyzing lecture structure and topics...")
        model = load_sentence_transformer_fast(embedding_model_name, device=device)
        try:
            passages = [f"passage: {c.text}" for c in chunks]
            if progress_cb:
                progress_cb(0.55, f"Embedding {len(passages)} chunks...")
            embeddings = model.encode(
                passages,
                batch_size=64 if device == "cuda" else 32,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
        finally:
            del model

    if progress_cb:
        progress_cb(0.85, "Detecting topic boundaries for timestamp notes...")
    boundaries = detect_chapter_boundaries_from_embeddings(
        chunks, embeddings, min_chapter_seconds=min_chapter_seconds, max_chapter_seconds=max_chapter_seconds
    )
    chapter_spans = assign_chapters(segments, chunks, boundaries)
    if progress_cb:
        progress_cb(1.0, f"Created {len(chunks)} chunks across {len(chapter_spans)} chapters.")
    return chunks, embeddings, chapter_spans, metrics["peak_mb"]