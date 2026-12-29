"""Stage 1: Whisper speech-to-text transcription using faster-whisper (+ CUDA batching)."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Callable

from eduscribe.schemas import TranscriptSegment
from eduscribe.vram import managed_gpu_stage

logger = logging.getLogger(__name__)


def clean_transcript_text(text: str) -> str:
    """Normalize whitespace in ASR output."""
    return re.sub(r"\s+", " ", text).strip()


def transcribe_audio(
    wav_path: Path,
    model_name: str = "large-v3-turbo",
    device: str = "cuda",
    compute_type: str = "int8",
    language: str = "en",
    beam_size: int = 5,
    duration_seconds: float = 0.0,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[TranscriptSegment], float]:
    """Transcribe a WAV file using faster-whisper with VAD filtering and CUDA batching."""
    from eduscribe.hub import load_whisper_fast

    effective_compute = compute_type if device == "cuda" else "int8"
    logger.info("Loading faster-whisper '%s' on %s (%s)", model_name, device, effective_compute)
    if progress_cb:
        progress_cb(0.02, "Preparing speech transcription...")

    segments: list[TranscriptSegment] = []
    with managed_gpu_stage("transcribe") as metrics:
        cpu_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        model = load_whisper_fast(model_name, device=device, compute_type=effective_compute, cpu_threads=cpu_threads)
        try:
            raw_segments = None
            info = None
            if device == "cuda":
                try:
                    from faster_whisper import BatchedInferencePipeline

                    batched = BatchedInferencePipeline(model=model)
                    raw_segments, info = batched.transcribe(
                        str(wav_path),
                        language=language or None,
                        beam_size=beam_size,
                        batch_size=8,
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 500},
                    )
                except Exception as exc:
                    logger.debug("BatchedInferencePipeline unavailable (%s); using standard transcribe.", exc)
                    raw_segments = None

            if raw_segments is None:
                raw_segments, info = model.transcribe(
                    str(wav_path),
                    language=language or None,
                    beam_size=beam_size,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=True,
                )

            total_dur = duration_seconds or getattr(info, "duration", 0.0) or 1.0
            seg_id = 0
            for seg in raw_segments:
                text = clean_transcript_text(seg.text)
                if not text:
                    continue
                segments.append(
                    TranscriptSegment(
                        id=seg_id,
                        start=round(float(seg.start), 2),
                        end=round(float(seg.end), 2),
                        text=text,
                    )
                )
                seg_id += 1
                if progress_cb:
                    frac = min(0.99, float(seg.end) / max(total_dur, 1.0))
                    progress_cb(frac, f"Transcribed {seg_id} segments ({seg.end:.0f}s / {total_dur:.0f}s)")
        finally:
            del model

    if progress_cb:
        progress_cb(1.0, f"Transcription complete ({len(segments)} segments).")
    return segments, metrics["peak_mb"]