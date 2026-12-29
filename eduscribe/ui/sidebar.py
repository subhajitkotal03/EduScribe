"""Sidebar controls for upload, YouTube ingestion, library switching, and GPU status."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import Settings
from eduscribe.schemas import LectureMetadata, format_timestamp
from eduscribe.storage import LectureStore


def render_sidebar(settings: Settings, store: LectureStore) -> dict:
    """Render sidebar and return user action/configuration dict."""
    actions: dict = {"process_upload": None, "process_youtube": None, "delete_id": None}

    with st.sidebar:
        st.markdown("## EduScribe Studio")


        # ---- Lecture Library ----
        st.markdown("### Saved Lectures")
        lectures: list[LectureMetadata] = store.list_lectures()
        if lectures:
            labels = {"": "— Select a saved lecture —"}
            for l in lectures:
                labels[l.lecture_id] = f"{l.title} ({format_timestamp(l.duration_seconds)})"
            ids = list(labels.keys())
            current = st.session_state.get("active_lecture_id") or ""
            default_idx = ids.index(current) if current in ids else 0
            selected_id = st.selectbox(
                "Choose a lecture",
                options=ids,
                index=default_idx,
                format_func=lambda x: labels[x],
                label_visibility="collapsed",
            )
            if selected_id != current:
                if selected_id:
                    st.session_state["active_lecture_id"] = selected_id
                else:
                    st.session_state.pop("active_lecture_id", None)
                st.session_state["seek_time"] = 0.0

            if selected_id and st.button("Delete Selected Lecture", use_container_width=True):
                actions["delete_id"] = selected_id
        else:
            st.caption("No lectures processed yet. Upload one below.")

        st.divider()

        # ---- Pipeline Settings ----
        st.markdown("### Processing Options")
        whisper_model = st.selectbox(
            "Whisper Model",
            options=["large-v3-turbo", "medium.en", "small.en", "base.en", "tiny.en"],
            index=0,
            help="Choose transcription accuracy. Default works well for Indian and varied English accents.",
        )
        translation_backend = st.selectbox(
            "Bengali Translation Engine",
            options=["auto", "indictrans2", "nllb"],
            index=0,
            help="Select the English-to-Bengali translation engine (auto recommended).",
        )
        translate_full = st.checkbox(
            "Translate full transcript to Bengali",
            value=settings.translate_full_transcript,
            help="Summary, Notes & Questions are always translated. Enabling full transcript takes longer.",
        )
        include_mcq = st.checkbox("Include MCQ practice questions", value=True)
        force_rerun = st.checkbox("Force rerun (ignore cached stages)", value=False)

        st.divider()

        # ---- New Lecture Upload ----
        st.markdown("### Add New Lecture")
        upload_title = st.text_input("Lecture Title (optional)", placeholder="Enter lecture title")
        uploaded = st.file_uploader(
            "Upload audio/video",
            type=["mp4", "mkv", "webm", "mov", "mp3", "wav", "m4a", "ogg"],
        )
        if uploaded is not None:
            if st.button("Process Lecture", type="primary", use_container_width=True):
                actions["process_upload"] = {
                    "file": uploaded,
                    "title": upload_title.strip() or Path(uploaded.name).stem,
                    "whisper_model": whisper_model,
                    "translation_backend": translation_backend,
                    "translate_full_transcript": translate_full,
                    "include_mcq": include_mcq,
                    "force_rerun": force_rerun,
                }

        if settings.enable_youtube:
            st.markdown("**Or paste a YouTube Lecture URL**")
            yt_url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                label_visibility="collapsed",
            )
            if st.button("Download & Process URL", use_container_width=True):
                if yt_url.strip():
                    actions["process_youtube"] = {
                        "url": yt_url.strip(),
                        "title": upload_title.strip() or None,
                        "whisper_model": whisper_model,
                        "translation_backend": translation_backend,
                        "translate_full_transcript": translate_full,
                        "include_mcq": include_mcq,
                        "force_rerun": force_rerun,
                    }
                else:
                    st.warning("Please paste a YouTube URL first.")

    return actions