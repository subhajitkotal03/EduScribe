"""Reusable Streamlit UI components for EduScribe."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from eduscribe.schemas import (
    ChapterNote,
    QuestionItem,
    SearchHit,
    StudyPack,
    format_timestamp,
)

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".m4v"}


def render_hero() -> None:
    st.markdown(
        """
        <div class="edu-hero">
            <h1>EduScribe</h1>
            <p>AI-Powered Lecture Accessibility Assistant &mdash; Searchable Transcripts &bull; Bengali Summaries &bull; Important Questions &bull; Timestamp Notes</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stats_bar(pack: StudyPack) -> None:
    m = pack.metadata
    cols = st.columns(5)
    stats = [
        (format_timestamp(m.duration_seconds, include_hours=m.duration_seconds >= 3600), "Duration"),
        (f"{m.word_count:,}", "Words"),
        (str(m.chapter_count), "Chapters"),
        (str(m.question_count), "Questions"),
        (f"{len(pack.segments):,}", "Segments"),
    ]
    for col, (val, lbl) in zip(cols, stats):
        col.markdown(
            f'<div class="edu-metric-box"><div class="edu-metric-val">{html.escape(val)}</div>'
            f'<div class="edu-metric-lbl">{html.escape(lbl)}</div></div>',
            unsafe_allow_html=True,
        )


def render_media_player(pack: StudyPack) -> None:
    """Render audio/video player anchored to session_state['seek_time']."""
    seek_sec = int(max(0, round(st.session_state.get("seek_time", 0.0))))
    source_path = Path(pack.metadata.source_path)
    audio_path = Path(pack.metadata.audio_path) if pack.metadata.audio_path else None

    if source_path.exists() and source_path.suffix.lower() in VIDEO_EXTS:
        st.video(str(source_path), start_time=seek_sec)
    elif audio_path and audio_path.exists():
        st.audio(str(audio_path), start_time=seek_sec)
    elif source_path.exists():
        st.audio(str(source_path), start_time=seek_sec)
    else:
        st.info("Original media file is no longer available locally, but all study notes remain accessible.")

    if seek_sec > 0:
        st.caption(f"Playback cursor set to `{format_timestamp(seek_sec)}`")


def jump_to(seconds: float) -> None:
    """Callback to update the active player timestamp."""
    st.session_state["seek_time"] = float(max(0.0, seconds))


def render_chapter_card(chapter: ChapterNote, key_prefix: str = "ch") -> None:
    span = f"{format_timestamp(chapter.start)} – {format_timestamp(chapter.end)}"
    with st.container(border=True):
        top_l, top_r = st.columns([5, 1])
        with top_l:
            st.markdown(
                f'<span class="edu-ts-badge">{span}</span> &nbsp; <strong>{html.escape(chapter.title_en)}</strong>',
                unsafe_allow_html=True,
            )
            if chapter.title_bn:
                st.markdown(f'<div class="bn-text"><strong>বাংলা:</strong> {html.escape(chapter.title_bn)}</div>', unsafe_allow_html=True)
        with top_r:
            st.button(
                "Jump ▶",
                key=f"{key_prefix}_jump_{chapter.chapter_id}",
                on_click=jump_to,
                args=(chapter.start,),
                use_container_width=True,
            )

        if chapter.key_terms:
            chips = "".join(f'<span class="edu-chip">{html.escape(t)}</span>' for t in chapter.key_terms)
            st.markdown(chips, unsafe_allow_html=True)

        if chapter.summary_bn:
            st.markdown(
                f'<div class="edu-card-bn"><div class="bn-text"><strong>সারাংশ:</strong> {html.escape(chapter.summary_bn)}</div></div>',
                unsafe_allow_html=True,
            )
        st.write(chapter.summary_en)


def render_search_hit(hit: SearchHit, key_prefix: str, show_lecture_title: bool = False) -> None:
    span = f"{format_timestamp(hit.start)} – {format_timestamp(hit.end)}"
    title_part = f" · <em>{html.escape(hit.lecture_title)}</em>" if show_lecture_title and hit.lecture_title else ""
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                f'<span class="edu-ts-badge">{span}</span> '
                f'<span class="edu-score">Score {hit.score:.2f}</span>{title_part}',
                unsafe_allow_html=True,
            )
            st.write(hit.text_en)
            if hit.text_bn:
                st.markdown(f'<div class="bn-text" style="color:#0F766E;">{html.escape(hit.text_bn)}</div>', unsafe_allow_html=True)
        with c2:
            def _open_hit(lid: str = hit.lecture_id, ts: float = hit.start) -> None:
                st.session_state["active_lecture_id"] = lid
                st.session_state["seek_time"] = float(max(0.0, ts))

            st.button(
                "Jump ▶",
                key=f"{key_prefix}_{hit.lecture_id}_{hit.chunk_id}",
                on_click=_open_hit,
                use_container_width=True,
            )


def render_question_card(q: QuestionItem, idx: int, mode: str = "qa") -> None:
    ts = format_timestamp(q.timestamp)
    badge = "MCQ" if q.question_type == "mcq" else "Conceptual Q&A"
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        with c1:
            st.markdown(
                f'<span class="edu-ts-badge">{ts}</span> '
                f'<span class="edu-chip">{badge}</span> '
                f'<span class="edu-score">Priority {q.importance_score:.1f}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**Q{idx}. {html.escape(q.question_en)}**")
            if q.question_bn:
                st.markdown(f'<div class="bn-text"><strong>প্রশ্ন:</strong> {html.escape(q.question_bn)}</div>', unsafe_allow_html=True)
        with c2:
            st.button(
                f"Jump ▶",
                key=f"q_jump_{q.id}_{idx}",
                on_click=jump_to,
                args=(q.timestamp,),
                use_container_width=True,
            )

        if q.question_type == "mcq" and q.options_en and mode in ("qa", "mcq"):
            choice = st.radio(
                "Select your answer:",
                options=q.options_en,
                index=None,
                key=f"mcq_choice_{q.id}_{idx}",
                label_visibility="collapsed",
            )
            if choice is not None and q.correct_option_index is not None:
                correct = q.options_en[q.correct_option_index]
                if choice == correct:
                    st.success(f"Correct! {correct}")
                else:
                    st.error(f"Not quite. Correct answer: **{correct}**")

        with st.expander("Reveal Answer / উত্তর দেখুন"):
            st.write(q.answer_en)
            if q.answer_bn:
                st.markdown(f'<div class="bn-text" style="color:#0F766E;"><strong>উত্তর:</strong> {html.escape(q.answer_bn)}</div>', unsafe_allow_html=True)