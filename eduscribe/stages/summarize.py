"""Stage 3: Batched hierarchical map-reduce lecture summarization and chapter notes."""

from __future__ import annotations

import logging
import re
from typing import Callable

import torch

from eduscribe.hub import load_pretrained_fast
from eduscribe.schemas import ChapterNote, LectureSummary, TranscriptSegment
from eduscribe.stages.segment import extract_key_terms
from eduscribe.vram import managed_gpu_stage

logger = logging.getLogger(__name__)


def split_into_word_windows(text: str, max_words: int = 600, overlap_words: int = 40) -> list[str]:
    """Split long text into overlapping word windows under BART's 1024-token limit."""
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(start + 1, end - overlap_words)
    return windows


def trim_to_complete_sentence(text: str) -> str:
    """Drop trailing incomplete fragment if generation stopped mid-sentence."""
    text = text.strip()
    if not text or text.endswith((".", "!", "?", "।")):
        return text
    last_end = max(text.rfind("."), text.rfind("!"), text.rfind("?"), text.rfind("।"))
    if last_end > len(text) * 0.35:
        return text[: last_end + 1].strip()
    return text


def split_sentences(text: str) -> list[str]:
    """Split English text into clean sentences."""
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 3]


def _make_chapter_title(summary: str, key_terms: list[str], chapter_idx: int) -> str:
    if key_terms:
        return f"Part {chapter_idx + 1}: {', '.join(key_terms[:2])}"
    words = summary.split()[:6]
    if words:
        return f"Part {chapter_idx + 1}: {' '.join(words).rstrip('.,;:')}"
    return f"Part {chapter_idx + 1}"


def _run_bart_batch(
    model,
    tokenizer,
    texts: list[str],
    device: str,
    max_new_tokens: int = 130,
    min_length: int = 30,
    batch_size: int = 4,
) -> list[str]:
    """Batch-summarize multiple windows in parallel on GPU with identical beam-4 quality."""
    if not texts:
        return []
    outputs: list[str] = [""] * len(texts)
    to_run: list[tuple[int, str, int, int]] = []
    for i, t in enumerate(texts):
        wc = len(t.split())
        if wc < 60:
            outputs[i] = t.strip()
        else:
            adj_min = min(min_length, max(12, wc // 3))
            adj_max = max(adj_min + 20, min(max_new_tokens, int(wc * 0.85)))
            to_run.append((i, t, adj_min, adj_max))

    for start in range(0, len(to_run), batch_size):
        chunk = to_run[start : start + batch_size]
        chunk_texts = [x[1] for x in chunk]
        # Use conservative shared min/max bounds matching the shortest/longest item in batch
        batch_min = min(x[2] for x in chunk)
        batch_max = max(x[3] for x in chunk)
        inputs = tokenizer(
            chunk_texts,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=8 if device == "cuda" else None,
            max_length=1024,
            truncation=True,
        ).to(device)
        with torch.inference_mode():
            ids = model.generate(
                **inputs,
                num_beams=4,
                length_penalty=1.4,
                min_length=batch_min,
                max_length=batch_max,
                no_repeat_ngram_size=3,
                early_stopping=True,
                use_cache=True,
            )
        decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for (orig_idx, _, _, _), summ in zip(chunk, decoded):
            outputs[orig_idx] = trim_to_complete_sentence(summ)
    return outputs


def summarize_lecture(
    segments: list[TranscriptSegment],
    chapter_spans: list[tuple[int, float, float]],
    model_name: str = "facebook/bart-large-cnn",
    device: str = "cuda",
    window_words: int = 650,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[LectureSummary, list[ChapterNote], float]:
    """Generate global LectureSummary and per-chapter timestamped ChapterNotes."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if not segments:
        return LectureSummary(tldr_en="No speech content detected in lecture."), [], 0.0

    by_chapter: dict[int, list[TranscriptSegment]] = {}
    for seg in segments:
        by_chapter.setdefault(seg.chapter_id, []).append(seg)

    if not chapter_spans:
        chapter_spans = [(0, segments[0].start, segments[-1].end)]

    # Prepare all chapter windows upfront for high-throughput batched GPU execution
    chapter_jobs: list[tuple[int, float, float, str, list[str]]] = []
    flat_windows: list[str] = []
    window_slices: list[tuple[int, int]] = []
    for chap_id, c_start, c_end in chapter_spans:
        chap_segs = by_chapter.get(chap_id, [])
        full_text = " ".join(s.text for s in chap_segs).strip()
        if not full_text:
            continue
        wins = split_into_word_windows(full_text, max_words=window_words)
        s0 = len(flat_windows)
        flat_windows.extend(wins)
        window_slices.append((s0, len(flat_windows)))
        chapter_jobs.append((chap_id, c_start, c_end, full_text, wins))

    chapters: list[ChapterNote] = []
    batch_sz = 4 if device == "cuda" else 1
    with managed_gpu_stage("summarize") as metrics:
        if progress_cb:
            progress_cb(0.05, "Preparing summary generator...")
        tokenizer = load_pretrained_fast(AutoTokenizer, model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = load_pretrained_fast(AutoModelForSeq2SeqLM, model_name, dtype=dtype).to(device)
        model.eval()
        try:
            if progress_cb:
                progress_cb(0.25, f"Summarizing {len(flat_windows)} section(s)...")
            win_summaries = _run_bart_batch(
                model, tokenizer, flat_windows, device=device,
                max_new_tokens=140, min_length=30, batch_size=batch_sz,
            )

            # Reduce multi-window chapters in a single batched pass
            multi_indices: list[int] = []
            multi_inputs: list[str] = []
            chap_summaries: list[str] = []
            for j, (s0, s1) in enumerate(window_slices):
                partials = win_summaries[s0:s1]
                if len(partials) == 1:
                    chap_summaries.append(partials[0])
                else:
                    multi_indices.append(j)
                    multi_inputs.append(" ".join(partials))
                    chap_summaries.append("")

            if multi_inputs:
                reduced = _run_bart_batch(
                    model, tokenizer, multi_inputs, device=device,
                    max_new_tokens=160, min_length=35, batch_size=batch_sz,
                )
                for j, rs in zip(multi_indices, reduced):
                    chap_summaries[j] = rs

            for (chap_id, c_start, c_end, full_text, _), c_sum in zip(chapter_jobs, chap_summaries):
                key_terms = extract_key_terms(full_text, top_k=6)
                chapters.append(
                    ChapterNote(
                        chapter_id=chap_id,
                        title_en=_make_chapter_title(c_sum, key_terms, chap_id),
                        start=c_start,
                        end=c_end,
                        summary_en=c_sum,
                        key_terms=key_terms,
                        bullet_points_en=split_sentences(c_sum),
                    )
                )

            if progress_cb:
                progress_cb(0.85, "Synthesizing global lecture summary...")
            if len(chapters) <= 1 and chapters:
                tldr = chapters[0].summary_en
            else:
                all_sum = " ".join(c.summary_en for c in chapters)
                g_wins = split_into_word_windows(all_sum, max_words=window_words)
                if len(g_wins) == 1:
                    tldr = _run_bart_batch(
                        model, tokenizer, g_wins, device=device, max_new_tokens=180, min_length=45, batch_size=1
                    )[0]
                else:
                    mid = _run_bart_batch(
                        model, tokenizer, g_wins, device=device, max_new_tokens=120, min_length=30, batch_size=batch_sz
                    )
                    tldr = _run_bart_batch(
                        model, tokenizer, [" ".join(mid)], device=device, max_new_tokens=180, min_length=45, batch_size=1
                    )[0]

            global_bullets = [c.summary_en.split(". ")[0].rstrip(".") + "." for c in chapters if c.summary_en]
            summary = LectureSummary(tldr_en=tldr, bullets_en=global_bullets[:10])
        finally:
            del model, tokenizer

    if progress_cb:
        progress_cb(1.0, f"Generated summary and {len(chapters)} timestamped chapter notes.")
    return summary, chapters, metrics["peak_mb"]