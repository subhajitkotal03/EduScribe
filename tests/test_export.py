"""Unit tests for Markdown, SRT, WebVTT, JSON, and PDF exporters."""

from eduscribe.export import export_json, export_markdown, export_pdf_bytes, export_subtitles
from eduscribe.schemas import (
    ChapterNote,
    LectureMetadata,
    LectureSummary,
    QuestionItem,
    StudyPack,
    TranscriptSegment,
)


def _sample_pack() -> StudyPack:
    return StudyPack(
        metadata=LectureMetadata(
            lecture_id="demo01", title="Neural Networks 101", source_path="demo.mp4",
            duration_seconds=125.0, word_count=40, chapter_count=1, question_count=1,
            whisper_model="large-v3-turbo", translation_backend="indictrans2", status="completed",
        ),
        segments=[
            TranscriptSegment(id=0, start=0.0, end=5.5, text="Welcome to neural networks.", text_bn="নিউরাল নেটওয়ার্কে স্বাগতম।"),
            TranscriptSegment(id=1, start=5.5, end=12.0, text="Today we learn backpropagation.", text_bn="আজ আমরা ব্যাকপ্রোপাগেশন শিখব।"),
        ],
        chapters=[
            ChapterNote(
                chapter_id=0, title_en="Part 1: Intro", title_bn="পর্ব ১: ভূমিকা",
                start=0.0, end=12.0, summary_en="Overview of neural networks.",
                summary_bn="নিউরাল নেটওয়ার্কের সংক্ষিপ্ত ধারণা।", key_terms=["Backpropagation"],
            )
        ],
        summary=LectureSummary(tldr_en="Intro to NNs.", tldr_bn="নিউরাল নেটওয়ার্কের পরিচিতি।"),
        questions=[
            QuestionItem(
                id=0, chapter_id=0, timestamp=5.5,
                question_en="What algorithm computes gradients?",
                question_bn="কোন অ্যালগরিদম গ্রেডিয়েন্ট গণনা করে?",
                answer_en="Backpropagation", answer_bn="ব্যাকপ্রোপাগেশন",
                question_type="mcq", options_en=["Backpropagation", "K-Means", "PCA", "DFS"], correct_option_index=0,
            )
        ],
    )


def test_exports_content():
    pack = _sample_pack()
    md = export_markdown(pack)
    assert "Neural Networks 101" in md
    assert "বাংলা সারসংক্ষেপ" in md
    assert "ব্যাকপ্রোপাগেশন" in md

    srt = export_subtitles(pack, mode="en", vtt=False)
    assert "00:00:00,000 --> 00:00:05,500" in srt

    vtt = export_subtitles(pack, mode="bilingual", vtt=True)
    assert vtt.startswith("WEBVTT")
    assert "নিউরাল নেটওয়ার্কে স্বাগতম।" in vtt

    js = export_json(pack)
    assert '"lecture_id": "demo01"' in js

    pdf = export_pdf_bytes(pack, font_path=None)
    assert pdf.startswith(b"%PDF")