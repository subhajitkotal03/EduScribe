"""Unit tests for FAISS IndexFlatIP persistence, search, and multi-lecture merge."""

import numpy as np

from eduscribe.schemas import LectureChunk
from eduscribe.stages.index import (
    build_and_save_faiss_index,
    search_index_dir,
    search_multiple_lectures,
)


def test_faiss_save_and_search(tmp_path):
    chunks = [
        LectureChunk(chunk_id=0, chapter_id=0, start=0.0, end=30.0, text="Linear regression fits a line.", text_bn="লিনিয়ার রিগ্রেশন।"),
        LectureChunk(chunk_id=1, chapter_id=0, start=30.0, end=60.0, text="PCA reduces dimensionality.", text_bn="পিসিএ মাত্রা কমায়।"),
    ]
    embs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    idx_dir = tmp_path / "lec1"
    build_and_save_faiss_index(chunks, embs, idx_dir, lecture_id="lec1", lecture_title="ML Basics")

    q = np.array([0.0, 0.99, 0.01, 0.0], dtype=np.float32)
    hits = search_index_dir(idx_dir, "PCA", q, top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == 1
    assert hits[0].text_bn == "পিসিএ মাত্রা কমায়।"
    assert hits[0].score > hits[1].score


def test_search_multiple_lectures(tmp_path):
    d1 = tmp_path / "l1"
    d2 = tmp_path / "l2"
    c1 = [LectureChunk(chunk_id=0, chapter_id=0, start=0.0, end=10.0, text="Sorting algorithms.")]
    c2 = [LectureChunk(chunk_id=0, chapter_id=0, start=5.0, end=15.0, text="Neural network backpropagation.")]
    build_and_save_faiss_index(c1, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), d1, "l1", "Algo")
    build_and_save_faiss_index(c2, np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32), d2, "l2", "DL")

    q = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    hits = search_multiple_lectures([d1, d2], "backpropagation", q, top_k=2)
    assert hits[0].lecture_id == "l2"
    assert hits[0].lecture_title == "DL"