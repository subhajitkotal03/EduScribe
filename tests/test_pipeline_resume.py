"""Verify PipelineOrchestrator resumes from disk checkpoints without re-running models."""

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import Settings
from eduscribe.pipeline import PipelineOrchestrator
from eduscribe.schemas import (
    ChapterNote,
    LectureChunk,
    LectureSummary,
    QuestionItem,
    TranscriptSegment,
)
from eduscribe.storage import atomic_write_json, compute_lecture_id


def _create_tiny_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))


def test_pipeline_resumes_cached_stages(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        lectures_dir=tmp_path / "data" / "lectures",
        db_path=tmp_path / "data" / "eduscribe.db",
        fonts_dir=tmp_path / "fonts",
        device="cpu",
    )
    settings.ensure_dirs()
    orch = PipelineOrchestrator(settings)

    src = tmp_path / "sample.wav"
    _create_tiny_wav(src)
    lid = compute_lecture_id(src)
    ldir = orch.store.lecture_dir(lid)
    _create_tiny_wav(ldir / "audio_16k.wav")

    # Pre-seed checkpoints for stages 1..5
    segs = [TranscriptSegment(id=0, start=0.0, end=1.0, text="Hello world.", text_bn="হ্যালো বিশ্ব।", chapter_id=0)]
    chunks = [LectureChunk(chunk_id=0, chapter_id=0, start=0.0, end=1.0, text="Hello world.", text_bn="হ্যালো বিশ্ব।")]
    chaps = [ChapterNote(chapter_id=0, title_en="Part 1", title_bn="পর্ব ১", start=0.0, end=1.0, summary_en="Hi.", summary_bn="হাই।")]
    qs = [QuestionItem(id=0, chapter_id=0, timestamp=0.0, question_en="Who?", question_bn="কে?", answer_en="World.", answer_bn="বিশ্ব।")]
    summ = LectureSummary(tldr_en="Short.", tldr_bn="সংক্ষিপ্ত।", translation_backend="cache")

    orch.store.save_models(lid, "transcript.json", segs)
    orch.store.save_models(lid, "chunks.json", chunks)
    orch.store.save_models(lid, "chapters.json", chaps)
    orch.store.save_models(lid, "questions.json", qs)
    atomic_write_json(ldir / "summary.json", summ.model_dump())
    atomic_write_json(ldir / "chapter_spans.json", [[0, 0.0, 1.0]])
    np.save(str(ldir / "embeddings.npy"), np.ones((1, 4), dtype=np.float32))

    # Assert heavy model stages are NOT invoked
    with patch("eduscribe.pipeline.transcribe_audio", side_effect=AssertionError("Should skip ASR")), \
         patch("eduscribe.pipeline.summarize_lecture", side_effect=AssertionError("Should skip summary")), \
         patch("eduscribe.pipeline.generate_questions", side_effect=AssertionError("Should skip QG")), \
         patch("eduscribe.pipeline.translate_texts", side_effect=AssertionError("Should skip translate")):
        pack = orch.process_lecture(src, title="Cached Test", translate_full_transcript=True)

    assert pack.metadata.status == "completed"
    assert pack.summary.tldr_bn == "সংক্ষিপ্ত।"
    assert (ldir / "faiss.index").exists()