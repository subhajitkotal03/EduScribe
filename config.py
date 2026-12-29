"""Centralized configuration for EduScribe using Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="EDUSCRIBE_",
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    lectures_dir: Path = PROJECT_ROOT / "data" / "lectures"
    db_path: Path = PROJECT_ROOT / "data" / "eduscribe.db"
    fonts_dir: Path = PROJECT_ROOT / "assets" / "fonts"

    # Compute device
    device: Literal["auto", "cuda", "cpu"] = "auto"

    # Hugging Face token (read from HF_TOKEN directly without prefix)
    hf_token: str | None = Field(default=None, alias="HF_TOKEN")

    # Stage 1: Whisper ASR
    whisper_model: str = "large-v3-turbo"
    whisper_compute_type: str = "int8"
    whisper_language: str = "en"
    whisper_beam_size: int = 5

    # Stage 2: Chunking, Topic Segmentation & FAISS Embeddings
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    chunk_target_words: int = 140
    chunk_overlap_words: int = 30
    min_chapter_seconds: float = 120.0
    max_chapter_seconds: float = 720.0

    # Stage 3: Summarization
    summarizer_model: str = "facebook/bart-large-cnn"
    summary_window_words: int = 650

    # Stage 4: Question Generation
    qg_model: str = "valhalla/t5-base-qg-hl"
    max_questions_per_chapter: int = 3
    max_total_questions: int = 15

    # Stage 5: Translation (English -> Bengali)
    translation_model: str = "ai4bharat/indictrans2-en-indic-dist-200M"
    translation_fallback_model: str = "facebook/nllb-200-distilled-600M"
    translation_backend: Literal["auto", "indictrans2", "nllb"] = "auto"
    src_lang_flores: str = "eng_Latn"
    tgt_lang_flores: str = "ben_Beng"
    translation_batch_size: int = 32
    translate_full_transcript: bool = False

    # Live lecture recording & streaming transcription
    live_whisper_model: str = "small"
    live_step_seconds: float = 1.0
    live_max_buffer_seconds: float = 18.0
    live_silence_rms: float = 0.008
    live_silence_flush_seconds: float = 1.3
    live_enable_bn_captions: bool = True

    # Optional features
    enable_youtube: bool = True

    def resolve_device(self) -> str:
        """Return concrete torch device string ('cuda' or 'cpu')."""
        if self.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return self.device

    def ensure_dirs(self) -> None:
        """Ensure runtime directories exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lectures_dir.mkdir(parents=True, exist_ok=True)
        self.fonts_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Create and return a Settings instance with directories ensured."""
    settings = Settings()
    settings.ensure_dirs()
    return settings