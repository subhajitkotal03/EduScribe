"""Cache-first Hugging Face model loaders to skip slow network HEAD checks when cached."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def load_pretrained_fast(loader_cls: Any, model_name: str, **kwargs: Any) -> Any:
    """Try local_files_only=True first (~18x faster); fall back to online download if uncached."""
    if "local_files_only" in kwargs:
        return loader_cls.from_pretrained(model_name, **kwargs)
    try:
        return loader_cls.from_pretrained(model_name, local_files_only=True, **kwargs)
    except Exception:
        logger.debug("Model '%s' not fully cached locally; fetching online.", model_name)
        return loader_cls.from_pretrained(model_name, **kwargs)


def load_sentence_transformer_fast(model_name: str, device: str = "cpu") -> Any:
    """Load SentenceTransformer from local cache first; use FP16 on CUDA for 2x throughput."""
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        logger.debug("Embedding model '%s' not cached locally; fetching online.", model_name)
        model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        try:
            model = model.half()
        except Exception:
            pass
    return model


def load_whisper_fast(model_name: str, device: str, compute_type: str, cpu_threads: int = 4) -> Any:
    """Load faster-whisper from local cache first to avoid slow/hanging Hub checks."""
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
            local_files_only=True,
        )
    except Exception:
        logger.debug("Whisper model '%s' not cached locally; fetching online.", model_name)
        return WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
