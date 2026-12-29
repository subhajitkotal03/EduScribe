"""Unit tests for EduScribe schemas and timestamp formatting."""

from eduscribe.schemas import (
    ChapterNote,
    LectureMetadata,
    LectureSummary,
    QuestionItem,
    StudyPack,
    TranscriptSegment,
    format_srt_timestamp,
    format_timestamp,
)


def test_timestamp_formatting():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.4) == "01:05"
    assert format_timestamp(3661) == "01:01:01"
    assert format_timestamp(65, include_hours=True) == "00:01:05"
    assert format_srt_timestamp(65.432, vtt=False) == "00:01:05,432"
    assert format_srt_timestamp(65.432, vtt=True) == "00:01:05.432"


def test_bengali_unicode_roundtrip():
    seg = TranscriptSegment(
        id=0, start=0.0, end=5.2,
        text="Gradient descent minimizes the loss function.",
        text_bn="গ্রেডিয়েন্ট ডিসেন্ট লস ফাংশনকে সর্বনিম্ন করে।",
    )
    pack = StudyPack(
        metadata=LectureMetadata(lecture_id="abc123", title="ML Intro", source_path="demo.mp4"),
        segments=[seg],
        chapters=[
            ChapterNote(
                chapter_id=0, title_en="Part 1: Optimization", title_bn="পর্ব ১: অপটিমাইজেশন",
                start=0.0, end=5.2, summary_en="Intro.", summary_bn="ভূমিকা।",
            )
        ],
        summary=LectureSummary(tldr_en="Short.", tldr_bn="সংক্ষিপ্ত সারসংক্ষেপ।"),
        questions=[
            QuestionItem(
                id=0, chapter_id=0, timestamp=1.0,
                question_en="What does gradient descent minimize?",
                question_bn="গ্রেডিয়েন্ট ডিসেন্ট কী সর্বনিম্ন করে?",
                answer_en="The loss function.",
                answer_bn="লস ফাংশন।",
            )
        ],
    )
    reloaded = StudyPack(**pack.model_dump())
    assert reloaded.segments[0].text_bn == "গ্রেডিয়েন্ট ডিসেন্ট লস ফাংশনকে সর্বনিম্ন করে।"
    assert reloaded.summary.tldr_bn == "সংক্ষিপ্ত সারসংক্ষেপ।"
    assert reloaded.questions[0].question_bn == "গ্রেডিয়েন্ট ডিসেন্ট কী সর্বনিম্ন করে?"