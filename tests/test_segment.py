"""Unit tests for overlapping chunking and topic boundary detection."""

import numpy as np

from eduscribe.schemas import TranscriptSegment
from eduscribe.stages.segment import (
    assign_chapters,
    build_chunks,
    detect_chapter_boundaries_from_embeddings,
    extract_key_terms,
)


def _make_segments(n: int = 12, words_each: int = 35, step_sec: float = 30.0):
    segs = []
    for i in range(n):
        text = " ".join([f"concept{i // 4}"] * (words_each - 1)) + "."
        segs.append(TranscriptSegment(id=i, start=i * step_sec, end=(i + 1) * step_sec, text=text))
    return segs


def test_build_chunks_monotonic_and_covers_all():
    segs = _make_segments(10, words_each=40, step_sec=20.0)
    chunks = build_chunks(segs, target_words=100, overlap_words=35)
    assert len(chunks) >= 3
    for i in range(len(chunks) - 1):
        assert chunks[i].start <= chunks[i + 1].start
        assert chunks[i].start < chunks[i].end
    assert chunks[-1].end == segs[-1].end


def test_detect_boundaries_on_topic_shift():
    segs = _make_segments(12, words_each=50, step_sec=40.0)
    chunks = build_chunks(segs, target_words=50, overlap_words=0)
    # Construct orthogonal topic blocks of 4 chunks each
    embs = []
    for idx in range(len(chunks)):
        v = np.zeros(8, dtype=np.float32)
        v[idx // 4] = 1.0
        embs.append(v)
    emb_arr = np.vstack(embs)
    boundaries = detect_chapter_boundaries_from_embeddings(
        chunks, emb_arr, min_chapter_seconds=80.0, max_chapter_seconds=900.0, z_threshold=0.4
    )
    assert boundaries[0] == 0
    assert len(boundaries) >= 2
    spans = assign_chapters(segs, chunks, boundaries)
    assert len(spans) == len(boundaries)


def test_extract_key_terms():
    text = (
        "Gradient descent optimizes neural networks by computing gradients. "
        "Backpropagation applies the chain rule across layers in neural networks. "
        "Learning rate controls step size during gradient descent updates."
    )
    terms = extract_key_terms(text, top_k=4)
    assert len(terms) > 0