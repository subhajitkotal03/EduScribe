"""Verify ingest_live_session reuses live transcript and boosts bookmarked questions."""

import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import Settings
from eduscribe.pipeline import PipelineOrchestrator
from eduscribe.schemas import (
    ChapterNote,
    LectureBookmark,
    LectureChunk,
    LectureSummary,
    QuestionItem,
    TranscriptSegment,
)
from eduscribe.storage import atomic_write_json, compute_lecture_id


def _make_wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(seconds * rate))


def test_ingest_live_session_skips_asr_and_keeps_bookmarks(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        lectures_dir=tmp_path / "data" / "lectures",
        db_path=tmp_path / "data" / "eduscribe.db",
        fonts_dir=tmp_path / "fonts",
        device="cpu",
    )
    settings.ensure_dirs()
    orch = PipelineOrchestrator(settings)

    wav = tmp_path / "live_recording.wav"
    _make_wav(wav, seconds=2.0)
    lid = compute_lecture_id(wav)
    ldir = orch.store.lecture_dir(lid)

    live_segs = [TranscriptSegment(id=0, start=0.0, end=2.0, text="Dynamic programming uses memoization.", text_bn="ডাইনামিক প্রোগ্রামিং।", chapter_id=0)]
    chunks = [LectureChunk(chunk_id=0, chapter_id=0, start=0.0, end=2.0, text="Dynamic programming uses memoization.", text_bn="ডাইনামিক প্রোগ্রামিং।")]
    chaps = [ChapterNote(chapter_id=0, title_en="Part 1", title_bn="পর্ব ১", start=0.0, end=2.0, summary_en="DP intro.", summary_bn="ডিপি ভূমিকা।")]
    qs = [QuestionItem(id=0, chapter_id=0, timestamp=0.0, question_en="What does DP use?", question_bn="ডিপি কী ব্যবহার করে?", answer_en="Memoization.", answer_bn="মেমোইজেশন।")]
    summ = LectureSummary(tldr_en="DP.", tldr_bn="ডিপি।", translation_backend="cache")
    bms = [LectureBookmark(id=0, timestamp=0.5, note="Exam tip!")]

    orch.store.save_models(lid, "chunks.json", chunks)
    orch.store.save_models(lid, "chapters.json", chaps)
    orch.store.save_models(lid, "questions.json", qs)
    atomic_write_json(ldir / "summary.json", summ.model_dump())
    atomic_write_json(ldir / "chapter_spans.json", [[0, 0.0, 2.0]])
    np.save(str(ldir / "embeddings.npy"), np.ones((1, 4), dtype=np.float32))

    with patch("eduscribe.pipeline.transcribe_audio", side_effect=AssertionError("Must reuse live transcript")):
        pack = orch.ingest_live_session(
            wav_path=wav,
            live_segments=live_segs,
            bookmarks=bms,
            title="Algorithms Live",
            retranscribe_high_accuracy=False,
            translate_full_transcript=True,
        )

    assert pack.metadata.status == "completed"
    assert pack.bookmarks == bms
    assert pack.segments[0].text == "Dynamic programming uses memoization."