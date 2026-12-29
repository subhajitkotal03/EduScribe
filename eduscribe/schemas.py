"""Typed data models shared across pipeline stages, storage, search, export, and UI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(seconds: float, include_hours: bool = False) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if include_hours or hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float, vtt: bool = False) -> str:
    """Format seconds for SRT (HH:MM:SS,mmm) or WebVTT (HH:MM:SS.mmm)."""
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hrs:02d}:{mins:02d}:{secs:02d}{sep}{ms:03d}"


class TranscriptSegment(BaseModel):
    """Single timestamped segment produced by Whisper."""

    id: int
    start: float
    end: float
    text: str
    text_bn: str | None = None
    chapter_id: int = 0


class LectureChunk(BaseModel):
    """Overlapping semantic chunk used for FAISS retrieval and context linking."""

    chunk_id: int
    chapter_id: int
    start: float
    end: float
    text: str
    text_bn: str | None = None


class ChapterNote(BaseModel):
    """Timestamped chapter note produced by topic segmentation and summarization."""

    chapter_id: int
    title_en: str
    title_bn: str | None = None
    start: float
    end: float
    summary_en: str
    summary_bn: str | None = None
    key_terms: list[str] = Field(default_factory=list)
    bullet_points_en: list[str] = Field(default_factory=list)
    bullet_points_bn: list[str] = Field(default_factory=list)


class QuestionItem(BaseModel):
    """Important exam-oriented question with answer and source timestamp."""

    id: int
    chapter_id: int
    timestamp: float
    question_en: str
    question_bn: str | None = None
    answer_en: str
    answer_bn: str | None = None
    importance_score: float = 1.0
    question_type: Literal["short_answer", "mcq"] = "short_answer"
    options_en: list[str] = Field(default_factory=list)
    options_bn: list[str] = Field(default_factory=list)
    correct_option_index: int | None = None


class LectureSummary(BaseModel):
    """Global bilingual lecture summary."""

    tldr_en: str
    tldr_bn: str | None = None
    bullets_en: list[str] = Field(default_factory=list)
    bullets_bn: list[str] = Field(default_factory=list)
    translation_backend: str | None = None


class SearchHit(BaseModel):
    """Result item returned by FAISS semantic search."""

    lecture_id: str
    lecture_title: str = ""
    chunk_id: int
    chapter_id: int
    start: float
    end: float
    score: float
    text_en: str
    text_bn: str | None = None


class LectureMetadata(BaseModel):
    """Persistent metadata stored in SQLite for each processed lecture."""

    lecture_id: str
    title: str
    source_path: str
    audio_path: str | None = None
    source_type: Literal["upload", "youtube", "local"] = "upload"
    duration_seconds: float = 0.0
    word_count: int = 0
    chapter_count: int = 0
    question_count: int = 0
    has_bengali_transcript: bool = False
    translation_backend: str | None = None
    whisper_model: str = ""
    status: Literal["pending", "processing", "completed", "failed"] = "pending"
    error_message: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class LectureBookmark(BaseModel):
    """Timestamped highlight added by a student during a live lecture."""

    id: int
    timestamp: float
    note: str = "Marked important during live lecture"


class LiveSnapshot(BaseModel):
    """Thread-safe snapshot polled by the Streamlit live studio fragment."""

    status: Literal["idle", "recording", "paused", "stopping", "completed", "error"] = "idle"
    elapsed_seconds: float = 0.0
    rms_level: float = 0.0
    voice_state: str = "silent"
    active_device_name: str = ""
    committed_segments: list[TranscriptSegment] = Field(default_factory=list)
    provisional_text: str = ""
    bookmarks: list[LectureBookmark] = Field(default_factory=list)
    live_bn_enabled: bool = False
    live_bn_backend: str | None = None
    error_message: str | None = None


class StudyPack(BaseModel):
    """Complete processed lecture package combining all EduScribe artifacts."""

    metadata: LectureMetadata
    segments: list[TranscriptSegment] = Field(default_factory=list)
    chunks: list[LectureChunk] = Field(default_factory=list)
    chapters: list[ChapterNote] = Field(default_factory=list)
    summary: LectureSummary | None = None
    questions: list[QuestionItem] = Field(default_factory=list)
    bookmarks: list[LectureBookmark] = Field(default_factory=list)
    stage_timings: dict[str, float] = Field(default_factory=dict)
    stage_vram_mb: dict[str, float] = Field(default_factory=dict)


class StageProgress(BaseModel):
    """Progress payload emitted during pipeline execution."""

    stage: str
    stage_index: int
    total_stages: int
    fraction: float  # 0.0 .. 1.0 within current stage
    overall_fraction: float  # 0.0 .. 1.0 overall
    message: str
    extra: dict[str, Any] = Field(default_factory=dict)