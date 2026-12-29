"""Resumable sequential PipelineOrchestrator for EduScribe."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np

from config import Settings, get_settings
from eduscribe.schemas import (
    ChapterNote,
    LectureBookmark,
    LectureChunk,
    LectureMetadata,
    LectureSummary,
    QuestionItem,
    StageProgress,
    StudyPack,
    TranscriptSegment,
)
from eduscribe.stages.audio import download_youtube_audio, extract_audio_wav, get_wav_duration
from eduscribe.stages.index import build_and_save_faiss_index
from eduscribe.stages.questions import generate_questions
from eduscribe.stages.segment import assign_chapters, segment_and_embed_chunks
from eduscribe.stages.summarize import summarize_lecture
from eduscribe.stages.transcribe import transcribe_audio
from eduscribe.stages.translate import translate_texts
from eduscribe.storage import LectureStore, atomic_write_json, compute_lecture_id, read_json
from eduscribe.vram import configure_runtime_performance

logger = logging.getLogger(__name__)

STAGE_NAMES = [
    "audio",
    "transcribe",
    "segment_embed",
    "summarize",
    "questions",
    "translate",
    "index",
]


class PipelineOrchestrator:
    """Runs all EduScribe stages sequentially with disk checkpoints and GPU cleanup."""

    def __init__(self, settings: Settings | None = None) -> None:
        configure_runtime_performance()
        self.settings = settings or get_settings()
        self.store = LectureStore(self.settings.db_path, self.settings.lectures_dir)

    def _emit(
        self,
        callback: Callable[[StageProgress], None] | None,
        stage_idx: int,
        stage: str,
        fraction: float,
        message: str,
    ) -> None:
        if not callback:
            return
        total = len(STAGE_NAMES)
        overall = min(1.0, (stage_idx + max(0.0, min(1.0, fraction))) / total)
        callback(
            StageProgress(
                stage=stage,
                stage_index=stage_idx,
                total_stages=total,
                fraction=fraction,
                overall_fraction=overall,
                message=message,
            )
        )

    def process_lecture(
        self,
        source_path: Path,
        title: str | None = None,
        source_type: str = "upload",
        whisper_model: str | None = None,
        translate_full_transcript: bool | None = None,
        include_mcq: bool = True,
        translation_backend: str | None = None,
        bookmarks: list[LectureBookmark] | None = None,
        force_rerun: bool = False,
        progress_cb: Callable[[StageProgress], None] | None = None,
    ) -> StudyPack:
        """Process a local audio/video lecture into a complete bilingual StudyPack."""
        s = self.settings
        device = s.resolve_device()
        w_model = whisper_model or s.whisper_model
        do_full_bn = s.translate_full_transcript if translate_full_transcript is None else translate_full_transcript
        t_backend = translation_backend or s.translation_backend

        lecture_id = compute_lecture_id(source_path, salt="")
        ldir = self.store.lecture_dir(lecture_id)
        lecture_title = title or source_path.stem.replace("_", " ").replace("-", " ").strip().title()

        # Copy source media into lecture folder for reliable player access
        stored_media = ldir / f"media{source_path.suffix.lower()}"
        if not stored_media.exists() and source_path.resolve() != stored_media.resolve():
            shutil.copy2(source_path, stored_media)
        elif not stored_media.exists():
            stored_media = source_path

        existing_meta = self.store.get_metadata(lecture_id)
        meta = existing_meta or LectureMetadata(
            lecture_id=lecture_id,
            title=lecture_title,
            source_path=str(stored_media),
            source_type=source_type,  # type: ignore[arg-type]
            whisper_model=w_model,
        )
        meta.title = lecture_title
        meta.source_path = str(stored_media)
        meta.whisper_model = w_model
        meta.status = "processing"
        meta.error_message = None
        self.store.upsert_metadata(meta)

        timings: dict[str, float] = {}
        vram_mb: dict[str, float] = {}

        try:
            # ---- Stage 0: Audio Extraction ----
            t0 = time.perf_counter()
            wav_path = ldir / "audio_16k.wav"
            if force_rerun or not wav_path.exists():
                self._emit(progress_cb, 0, "audio", 0.1, "Extracting 16 kHz mono audio via ffmpeg...")
                duration = extract_audio_wav(stored_media, wav_path)
            else:
                duration = get_wav_duration(wav_path)
                self._emit(progress_cb, 0, "audio", 1.0, f"Reusing cached audio ({duration:.1f}s).")
            meta.audio_path = str(wav_path)
            meta.duration_seconds = duration
            self.store.upsert_metadata(meta)
            timings["audio"] = round(time.perf_counter() - t0, 2)
            self._emit(progress_cb, 0, "audio", 1.0, f"Audio ready ({duration:.1f}s).")

            # ---- Stage 1: Whisper Transcription ----
            t0 = time.perf_counter()
            tr_path = self.store.checkpoint_path(lecture_id, "transcript.json")
            segments: list[TranscriptSegment] | None = (
                None if force_rerun else self.store.load_models(lecture_id, "transcript.json", TranscriptSegment)
            )
            if segments is None:
                segments, peak = transcribe_audio(
                    wav_path=wav_path,
                    model_name=w_model,
                    device=device,
                    compute_type=s.whisper_compute_type,
                    language=s.whisper_language,
                    beam_size=s.whisper_beam_size,
                    duration_seconds=duration,
                    progress_cb=lambda f, msg: self._emit(progress_cb, 1, "transcribe", f, msg),
                )
                self.store.save_models(lecture_id, "transcript.json", segments)
                vram_mb["transcribe"] = peak
            else:
                self._emit(progress_cb, 1, "transcribe", 1.0, f"Resumed transcript ({len(segments)} segments).")
            meta.word_count = sum(len(seg.text.split()) for seg in segments)
            timings["transcribe"] = round(time.perf_counter() - t0, 2)

            # ---- Stage 2: Chunking, Embeddings & Topic Segmentation ----
            t0 = time.perf_counter()
            emb_path = ldir / "embeddings.npy"
            spans_path = ldir / "chapter_spans.json"
            chunks = None if force_rerun else self.store.load_models(lecture_id, "chunks.json", LectureChunk)
            if chunks is None or not emb_path.exists() or not spans_path.exists():
                chunks, embeddings, chapter_spans, peak = segment_and_embed_chunks(
                    segments=segments,
                    embedding_model_name=s.embedding_model,
                    device=device,
                    target_words=s.chunk_target_words,
                    overlap_words=s.chunk_overlap_words,
                    min_chapter_seconds=s.min_chapter_seconds,
                    max_chapter_seconds=s.max_chapter_seconds,
                    progress_cb=lambda f, msg: self._emit(progress_cb, 2, "segment_embed", f, msg),
                )
                self.store.save_models(lecture_id, "chunks.json", chunks)
                self.store.save_models(lecture_id, "transcript.json", segments)
                np.save(str(emb_path), embeddings)
                atomic_write_json(spans_path, chapter_spans)
                vram_mb["segment_embed"] = peak
            else:
                embeddings = np.load(str(emb_path))
                raw_spans = read_json(spans_path)
                chapter_spans = [(int(a), float(b), float(c)) for a, b, c in raw_spans]
                # Ensure segments have consistent chapter assignments
                if segments and chapter_spans:
                    for seg in segments:
                        mid = 0.5 * (seg.start + seg.end)
                        assigned = chapter_spans[-1][0]
                        for cid, _, c_end in chapter_spans:
                            if mid <= c_end + 0.01:
                                assigned = cid
                                break
                        seg.chapter_id = assigned
                self._emit(progress_cb, 2, "segment_embed", 1.0, f"Resumed {len(chunks)} chunks / {len(chapter_spans)} chapters.")
            timings["segment_embed"] = round(time.perf_counter() - t0, 2)

            # ---- Stage 3: Hierarchical Summarization & Chapter Notes ----
            t0 = time.perf_counter()
            sum_path = self.store.checkpoint_path(lecture_id, "summary.json")
            chapters = None if force_rerun else self.store.load_models(lecture_id, "chapters.json", ChapterNote)
            summary: LectureSummary | None = (
                None if force_rerun or not sum_path.exists() else LectureSummary(**read_json(sum_path))
            )
            if chapters is None or summary is None:
                summary, chapters, peak = summarize_lecture(
                    segments=segments,
                    chapter_spans=chapter_spans,
                    model_name=s.summarizer_model,
                    device=device,
                    window_words=s.summary_window_words,
                    progress_cb=lambda f, msg: self._emit(progress_cb, 3, "summarize", f, msg),
                )
                atomic_write_json(sum_path, summary.model_dump())
                self.store.save_models(lecture_id, "chapters.json", chapters)
                vram_mb["summarize"] = peak
            else:
                self._emit(progress_cb, 3, "summarize", 1.0, f"Resumed summary ({len(chapters)} chapters).")
            meta.chapter_count = len(chapters)
            timings["summarize"] = round(time.perf_counter() - t0, 2)

            # ---- Stage 4: Important Questions Generation ----
            t0 = time.perf_counter()
            questions = None if force_rerun else self.store.load_models(lecture_id, "questions.json", QuestionItem)
            if questions is None:
                questions, peak = generate_questions(
                    segments=segments,
                    chapters=chapters,
                    model_name=s.qg_model,
                    device=device,
                    max_per_chapter=s.max_questions_per_chapter,
                    max_total=s.max_total_questions,
                    include_mcq=include_mcq,
                    bookmark_timestamps=[b.timestamp for b in bookmarks] if bookmarks else None,
                    progress_cb=lambda f, msg: self._emit(progress_cb, 4, "questions", f, msg),
                )
                self.store.save_models(lecture_id, "questions.json", questions)
                vram_mb["questions"] = peak
            else:
                self._emit(progress_cb, 4, "questions", 1.0, f"Resumed {len(questions)} questions.")
            meta.question_count = len(questions)
            timings["questions"] = round(time.perf_counter() - t0, 2)

            # ---- Stage 5: English -> Bengali Translation (IndicTrans2 + NLLB fallback) ----
            t0 = time.perf_counter()
            cache_path = ldir / "translation_cache.json"
            needs_bn = (
                force_rerun
                or not summary.tldr_bn
                or any(not c.summary_bn for c in chapters)
                or any(not q.question_bn for q in questions)
                or (do_full_bn and any(not seg.text_bn for seg in segments))
            )
            if needs_bn:
                # Assemble single flat translation batch to load IndicTrans2 exactly ONCE
                texts_to_tr: list[str] = [summary.tldr_en]
                texts_to_tr.extend(summary.bullets_en)
                for c in chapters:
                    texts_to_tr.append(c.title_en)
                    texts_to_tr.append(c.summary_en)
                    texts_to_tr.extend(c.bullet_points_en)
                for q in questions:
                    texts_to_tr.append(q.question_en)
                    texts_to_tr.append(q.answer_en)
                if do_full_bn:
                    texts_to_tr.extend(seg.text for seg in segments)
                    texts_to_tr.extend(ch.text for ch in chunks)

                translated, backend_used, peak = translate_texts(
                    texts=texts_to_tr,
                    preferred_backend=t_backend,
                    indic_model=s.translation_model,
                    nllb_model=s.translation_fallback_model,
                    device=device,
                    src_lang=s.src_lang_flores,
                    tgt_lang=s.tgt_lang_flores,
                    batch_size=s.translation_batch_size,
                    hf_token=s.hf_token,
                    cache_path=cache_path,
                    progress_cb=lambda f, msg: self._emit(progress_cb, 5, "translate", f, msg),
                )
                vram_mb["translate"] = peak
                ptr = 0
                summary.tldr_bn = translated[ptr]; ptr += 1
                nb = len(summary.bullets_en)
                summary.bullets_bn = translated[ptr : ptr + nb]; ptr += nb
                summary.translation_backend = backend_used
                for c in chapters:
                    c.title_bn = translated[ptr]; ptr += 1
                    c.summary_bn = translated[ptr]; ptr += 1
                    ncb = len(c.bullet_points_en)
                    c.bullet_points_bn = translated[ptr : ptr + ncb]; ptr += ncb
                for q in questions:
                    q.question_bn = translated[ptr]; ptr += 1
                    q.answer_bn = translated[ptr]; ptr += 1
                if do_full_bn:
                    for seg in segments:
                        seg.text_bn = translated[ptr]; ptr += 1
                    for ch in chunks:
                        ch.text_bn = translated[ptr]; ptr += 1
                    meta.has_bengali_transcript = True
                meta.translation_backend = backend_used

                atomic_write_json(sum_path, summary.model_dump())
                self.store.save_models(lecture_id, "chapters.json", chapters)
                self.store.save_models(lecture_id, "questions.json", questions)
                if do_full_bn:
                    self.store.save_models(lecture_id, "transcript.json", segments)
                    self.store.save_models(lecture_id, "chunks.json", chunks)
            else:
                self._emit(progress_cb, 5, "translate", 1.0, "Reusing cached Bengali translations.")
            timings["translate"] = round(time.perf_counter() - t0, 2)

            # ---- Stage 6: Persist FAISS Semantic Index ----
            t0 = time.perf_counter()
            self._emit(progress_cb, 6, "index", 0.2, "Building FAISS vector index...")
            build_and_save_faiss_index(
                chunks=chunks,
                embeddings=embeddings,
                index_dir=ldir,
                lecture_id=lecture_id,
                lecture_title=meta.title,
            )
            timings["index"] = round(time.perf_counter() - t0, 2)
            self._emit(progress_cb, 6, "index", 1.0, "FAISS index persisted.")

            meta.status = "completed"
            pack = StudyPack(
                metadata=meta,
                segments=segments,
                chunks=chunks,
                chapters=chapters,
                summary=summary,
                questions=questions,
                bookmarks=bookmarks or [],
                stage_timings=timings,
                stage_vram_mb=vram_mb,
            )
            self.store.save_study_pack(pack)
            return pack
        except Exception as exc:
            meta.status = "failed"
            meta.error_message = str(exc)
            self.store.upsert_metadata(meta)
            raise


    def ingest_live_session(
        self,
        wav_path: Path,
        live_segments: list[TranscriptSegment],
        bookmarks: list[LectureBookmark] | None = None,
        title: str | None = None,
        retranscribe_high_accuracy: bool = False,
        high_accuracy_model: str = "large-v3-turbo",
        translate_full_transcript: bool | None = None,
        include_mcq: bool = True,
        translation_backend: str | None = None,
        progress_cb: Callable[[StageProgress], None] | None = None,
    ) -> StudyPack:
        """Convert a finished live recording into a complete StudyPack."""
        lecture_id = compute_lecture_id(wav_path, salt="")
        ldir = self.store.lecture_dir(lecture_id)

        # Pre-seed normalized audio so Stage 0 is skipped cleanly
        dest_audio = ldir / "audio_16k.wav"
        if wav_path.resolve() != dest_audio.resolve():
            shutil.copy2(wav_path, dest_audio)

        # In fast-finish mode, reuse live committed segments so Stage 1 is skipped cleanly
        if not retranscribe_high_accuracy and live_segments:
            self.store.save_models(lecture_id, "transcript.json", live_segments)

        return self.process_lecture(
            source_path=wav_path,
            title=title or "Live Lecture",
            source_type="local",
            whisper_model=high_accuracy_model if retranscribe_high_accuracy else self.settings.live_whisper_model,
            translate_full_transcript=translate_full_transcript,
            include_mcq=include_mcq,
            translation_backend=translation_backend,
            bookmarks=bookmarks or [],
            force_rerun=False,
            progress_cb=progress_cb,
        )
    def process_youtube(
        self,
        url: str,
        **kwargs,
    ) -> StudyPack:
        """Download a YouTube lecture and run the full EduScribe pipeline."""
        tmp_dir = self.settings.data_dir / "yt_tmp" / str(int(time.time()))
        media_path, yt_title = download_youtube_audio(url, tmp_dir)
        try:
            return self.process_lecture(
                source_path=media_path,
                title=kwargs.pop("title", None) or yt_title,
                source_type="youtube",
                **kwargs,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_cli() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="EduScribe headless lecture pipeline")
    parser.add_argument("--input", required=True, help="Path to local audio/video lecture file")
    parser.add_argument("--title", default=None, help="Optional lecture display title")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--whisper-model", default=None)
    parser.add_argument("--full-bn", action="store_true", help="Translate full transcript to Bengali")
    parser.add_argument("--backend", default="auto", choices=["auto", "indictrans2", "nllb"])
    parser.add_argument("--force", action="store_true", help="Ignore cached checkpoints and rerun")
    args = parser.parse_args()

    settings = get_settings()
    settings.device = args.device  # type: ignore[assignment]
    orchestrator = PipelineOrchestrator(settings)

    def log_progress(p: StageProgress) -> None:
        print(f"[{p.overall_fraction * 100:5.1f}%] ({p.stage}) {p.message}")

    pack = orchestrator.process_lecture(
        source_path=Path(args.input),
        title=args.title,
        whisper_model=args.whisper_model,
        translate_full_transcript=args.full_bn,
        translation_backend=args.backend,
        force_rerun=args.force,
        progress_cb=log_progress,
    )
    print(f"\nCompleted: {pack.metadata.title} ({pack.metadata.lecture_id})")
    print(f"Timings (s): {pack.stage_timings}")
    print(f"Peak VRAM (MiB): {pack.stage_vram_mb}")


if __name__ == "__main__":
    run_cli()