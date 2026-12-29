"""SQLite metadata catalog and atomic per-stage JSON checkpoint storage."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Type, TypeVar

from pydantic import BaseModel

from eduscribe.schemas import (
    ChapterNote,
    LectureChunk,
    LectureMetadata,
    LectureSummary,
    QuestionItem,
    StudyPack,
    TranscriptSegment,
    utc_now_iso,
)

T = TypeVar("T", bound=BaseModel)


def compute_lecture_id(file_path: Path, salt: str = "") -> str:
    """Compute a stable short lecture ID from file content prefix/size or string."""
    hasher = hashlib.sha256()
    if file_path.exists() and file_path.is_file():
        size = file_path.stat().st_size
        hasher.update(str(size).encode("utf-8"))
        with file_path.open("rb") as f:
            hasher.update(f.read(2 * 1024 * 1024))
            if size > 4 * 1024 * 1024:
                f.seek(max(0, size - 1024 * 1024))
                hasher.update(f.read(1024 * 1024))
    else:
        hasher.update(str(file_path).encode("utf-8"))
    if salt:
        hasher.update(salt.encode("utf-8"))
    return hasher.hexdigest()[:12]


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON to disk via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class LectureStore:
    """Manages SQLite lecture library and per-lecture checkpoint files."""

    def __init__(self, db_path: Path, lectures_dir: Path) -> None:
        self.db_path = db_path
        self.lectures_dir = lectures_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.lectures_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lectures (
                    lecture_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    audio_path TEXT,
                    source_type TEXT DEFAULT 'upload',
                    duration_seconds REAL DEFAULT 0.0,
                    word_count INTEGER DEFAULT 0,
                    chapter_count INTEGER DEFAULT 0,
                    question_count INTEGER DEFAULT 0,
                    has_bengali_transcript INTEGER DEFAULT 0,
                    translation_backend TEXT,
                    whisper_model TEXT DEFAULT '',
                    status TEXT DEFAULT 'pending',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def lecture_dir(self, lecture_id: str) -> Path:
        """Return directory holding artifacts for a given lecture."""
        d = self.lectures_dir / lecture_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def checkpoint_path(self, lecture_id: str, name: str) -> Path:
        """Return path for a named checkpoint file (e.g., 'transcript.json')."""
        return self.lecture_dir(lecture_id) / name

    def upsert_metadata(self, meta: LectureMetadata) -> None:
        """Insert or update lecture metadata row in SQLite."""
        meta.updated_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO lectures (
                    lecture_id, title, source_path, audio_path, source_type,
                    duration_seconds, word_count, chapter_count, question_count,
                    has_bengali_transcript, translation_backend, whisper_model,
                    status, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lecture_id) DO UPDATE SET
                    title=excluded.title,
                    source_path=excluded.source_path,
                    audio_path=excluded.audio_path,
                    source_type=excluded.source_type,
                    duration_seconds=excluded.duration_seconds,
                    word_count=excluded.word_count,
                    chapter_count=excluded.chapter_count,
                    question_count=excluded.question_count,
                    has_bengali_transcript=excluded.has_bengali_transcript,
                    translation_backend=excluded.translation_backend,
                    whisper_model=excluded.whisper_model,
                    status=excluded.status,
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    meta.lecture_id,
                    meta.title,
                    meta.source_path,
                    meta.audio_path,
                    meta.source_type,
                    meta.duration_seconds,
                    meta.word_count,
                    meta.chapter_count,
                    meta.question_count,
                    int(meta.has_bengali_transcript),
                    meta.translation_backend,
                    meta.whisper_model,
                    meta.status,
                    meta.error_message,
                    meta.created_at,
                    meta.updated_at,
                ),
            )
            conn.commit()

    def get_metadata(self, lecture_id: str) -> LectureMetadata | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM lectures WHERE lecture_id = ?", (lecture_id,)
            ).fetchone()
        if not row:
            return None
        data = dict(row)
        data["has_bengali_transcript"] = bool(data["has_bengali_transcript"])
        return LectureMetadata(**data)

    def list_lectures(self) -> list[LectureMetadata]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lectures ORDER BY updated_at DESC"
            ).fetchall()
        items: list[LectureMetadata] = []
        for row in rows:
            data = dict(row)
            data["has_bengali_transcript"] = bool(data["has_bengali_transcript"])
            items.append(LectureMetadata(**data))
        return items

    def delete_lecture(self, lecture_id: str) -> None:
        """Delete lecture metadata row and its artifact directory."""
        import shutil

        with self._connect() as conn:
            conn.execute("DELETE FROM lectures WHERE lecture_id = ?", (lecture_id,))
            conn.commit()
        d = self.lectures_dir / lecture_id
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    # ---- Checkpoint helpers ----

    def save_models(self, lecture_id: str, name: str, models: list[BaseModel]) -> Path:
        path = self.checkpoint_path(lecture_id, name)
        atomic_write_json(path, [m.model_dump() for m in models])
        return path

    def load_models(self, lecture_id: str, name: str, cls: Type[T]) -> list[T] | None:
        path = self.checkpoint_path(lecture_id, name)
        if not path.exists():
            return None
        return [cls(**item) for item in read_json(path)]

    def save_study_pack(self, pack: StudyPack) -> Path:
        self.upsert_metadata(pack.metadata)
        path = self.checkpoint_path(pack.metadata.lecture_id, "study_pack.json")
        atomic_write_json(path, pack.model_dump())
        return path

    def load_study_pack(self, lecture_id: str) -> StudyPack | None:
        path = self.checkpoint_path(lecture_id, "study_pack.json")
        if path.exists():
            return StudyPack(**read_json(path))
        meta = self.get_metadata(lecture_id)
        if not meta:
            return None
        segments = self.load_models(lecture_id, "transcript.json", TranscriptSegment) or []
        chunks = self.load_models(lecture_id, "chunks.json", LectureChunk) or []
        chapters = self.load_models(lecture_id, "chapters.json", ChapterNote) or []
        questions = self.load_models(lecture_id, "questions.json", QuestionItem) or []
        summary_path = self.checkpoint_path(lecture_id, "summary.json")
        summary = LectureSummary(**read_json(summary_path)) if summary_path.exists() else None
        return StudyPack(
            metadata=meta,
            segments=segments,
            chunks=chunks,
            chapters=chapters,
            summary=summary,
            questions=questions,
        )