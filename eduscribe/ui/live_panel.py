"""Streamlit Live Lecture Studio panel with dominant-voice focus & flicker-free polling."""

from __future__ import annotations

import html

import streamlit as st

from config import Settings
from eduscribe.live.devices import list_input_devices
from eduscribe.live.session import LiveLectureSession
from eduscribe.pipeline import PipelineOrchestrator
from eduscribe.schemas import StageProgress, format_timestamp


@st.fragment(run_every=0.5)
def _render_live_feed(session: LiveLectureSession) -> None:
    snap = session.snapshot()

    c1, c2, c3 = st.columns([2, 1.5, 2.5])
    with c1:
        if snap.status == "recording":
            st.markdown('<span class="live-badge"><span class="live-dot"></span> LIVE RECORDING</span>', unsafe_allow_html=True)
        elif snap.status == "paused":
            st.markdown('<span class="edu-chip">PAUSED</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="edu-chip">{html.escape(snap.status.upper())}</span>', unsafe_allow_html=True)
    with c2:
        st.markdown(f"**Elapsed:** `{format_timestamp(snap.elapsed_seconds, include_hours=True)}`")
    with c3:
        if snap.voice_state == "dominant":
            meter_label = "Listening to loudest voice"
        elif snap.voice_state == "suppressed":
            meter_label = "Ignoring quiet background"
        else:
            meter_label = "Waiting for speech"
        st.progress(min(1.0, max(0.0, snap.rms_level)), text=f"{meter_label} ({int(snap.rms_level * 100)}%)")

    if snap.error_message:
        st.error(f"Live recording error: {snap.error_message}")
    if snap.live_bn_enabled and not snap.live_bn_backend:
        st.caption("Preparing Bengali captions...")
    elif snap.live_bn_enabled and snap.live_bn_backend and snap.live_bn_backend.startswith("unavailable"):
        st.warning("Live Bengali captions could not start; English transcription is continuing.")

    if snap.bookmarks:
        pills = "".join(
            f'<span class="bookmark-pill">★ {format_timestamp(b.timestamp)} &mdash; {html.escape(b.note)}</span>'
            for b in snap.bookmarks[-6:]
        )
        st.markdown(pills, unsafe_allow_html=True)

    st.markdown("#### Live Transcript")
    if snap.provisional_text:
        st.markdown(f'<div class="provisional-text">{html.escape(snap.provisional_text)}</div>', unsafe_allow_html=True)
    elif snap.status == "recording":
        st.caption("Listening closely to the loudest speaker...")

    if snap.committed_segments:
        st.write("")
        for seg in reversed(snap.committed_segments[-40:]):
            ts = format_timestamp(seg.start)
            bn_html = (
                f'<div class="bn-text" style="color:#0F766E;margin-top:0.2rem;">{html.escape(seg.text_bn)}</div>'
                if seg.text_bn else ""
            )
            st.markdown(
                f'<div class="edu-card" style="padding:0.75rem 1rem;margin-bottom:0.5rem;">'
                f'<span class="edu-ts-badge">{ts}</span> &nbsp; {html.escape(seg.text)}{bn_html}</div>',
                unsafe_allow_html=True,
            )


@st.cache_data(ttl=30, show_spinner=False)
def _cached_input_devices() -> list[dict]:
    return list_input_devices()


def render_live_studio(settings: Settings, orchestrator: PipelineOrchestrator) -> None:
    st.markdown("### Live Lecture Studio")
    st.caption(
        "Automatically locks onto the loudest speaker while suppressing quieter background voices and room noise. "
        "Audio and text save continuously, then build your full EduScribe Study Pack on Stop."
    )

    session: LiveLectureSession | None = st.session_state.get("live_session")
    snap = session.snapshot() if session is not None else None
    is_active = snap is not None and snap.status in ("recording", "paused")

    if not is_active:
        devices = _cached_input_devices()
        if not devices:
            st.error("No audio input devices detected. Check microphone permissions.")
            return

        with st.container(border=True):
            c1, c2 = st.columns([2, 2])
            with c1:
                live_title = st.text_input("Lecture Title", placeholder="Enter lecture title", key="live_lecture_title")
                dev_labels = {
                    d["index"]: f"{d['name']}" + (f" ({', '.join(['Default'] if d['is_default'] else []) + (', ' if d['is_default'] and d['is_virtual'] else '') + ('Virtual/System Audio' if d['is_virtual'] else '')})" if (d["is_default"] or d["is_virtual"]) else "")
                    for d in devices
                }
                selected_dev = st.selectbox("Microphone / Audio Input", options=list(dev_labels.keys()), format_func=lambda idx: dev_labels[idx], key="live_input_device")
                focus_loudest = st.checkbox(
                    "Focus on loudest voice (ignore quieter background voices)",
                    value=True,
                    help="Filters room hum and suppresses quieter speakers so only the dominant voice is transcribed.",
                    key="live_focus_loudest",
                )
            with c2:
                live_model = st.selectbox("Live Accuracy Mode", options=["small", "base", "large-v3-turbo"], index=0, help="Choose speed vs accuracy for live transcription.", key="live_whisper_model")
                live_bn = st.checkbox("Enable Live Bengali Captions (simultaneous EN -> BN)", value=settings.live_enable_bn_captions, help="Translates finalized lines into Bengali in real time as you speak.", key="live_bn_toggle")
                focus_mode = st.selectbox("Voice Focus Strength", options=["balanced", "strict", "relaxed"], index=0, disabled=not focus_loudest, help="Strict ignores nearly all distant voices; Balanced suits most classrooms; Relaxed captures softer speakers.", key="live_focus_mode")

            if st.button("Start Live Recording", type="primary", use_container_width=True):
                try:
                    new_session = LiveLectureSession(settings)
                    with st.spinner("Starting microphone and live transcription..."):
                        new_session.start(
                            title=live_title.strip() or None,
                            device_index=selected_dev,
                            whisper_model=live_model,
                            live_bn=live_bn,
                            focus_loudest_voice=focus_loudest,
                            focus_mode=focus_mode,
                            open_mic_stream=True,
                        )
                    st.session_state["live_session"] = new_session
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not start live recording: {exc}")
        return

    assert session is not None and snap is not None
    b1, b2, b3, b4 = st.columns([1.2, 1.8, 1.4, 1.8])
    with b1:
        if snap.status == "recording":
            if st.button("Pause", use_container_width=True):
                session.pause()
                st.rerun()
        else:
            if st.button("Resume", type="primary", use_container_width=True):
                session.resume()
                st.rerun()
    with b2:
        bm_note = st.text_input("Bookmark note", placeholder="Optional note", label_visibility="collapsed", key="bm_note_input")
    with b3:
        if st.button("★ Mark Important", use_container_width=True):
            bm = session.add_bookmark(bm_note or "Marked important during live lecture")
            st.toast(f"Bookmarked ★ {format_timestamp(bm.timestamp)}")
    with b4:
        stop_clicked = st.button("Stop & Build Study Pack", type="primary", use_container_width=True)

    retranscribe_hi = st.checkbox("Re-transcribe saved audio for maximum accuracy after stopping (slower)", value=False, key="live_retranscribe_hi")

    if stop_clicked:
        progress_bar = st.progress(0.0, text="Finalizing recording...")
        try:
            wav_path, segs, bms = session.stop_and_finalize()
            if not segs and wav_path.exists():
                st.warning("No live text was committed yet — analyzing saved audio now...")

            def _on_prog(p: StageProgress) -> None:
                progress_bar.progress(p.overall_fraction, text=f"[{p.stage_index + 1}/{p.total_stages}] {p.message}")

            pack = orchestrator.ingest_live_session(
                wav_path=wav_path,
                live_segments=segs,
                bookmarks=bms,
                title=session.title,
                retranscribe_high_accuracy=retranscribe_hi,
                translate_full_transcript=settings.translate_full_transcript,
                include_mcq=True,
                translation_backend=settings.translation_backend,
                progress_cb=_on_prog,
            )
            st.session_state["live_session"] = None
            st.session_state["active_lecture_id"] = pack.metadata.lecture_id
            st.session_state["seek_time"] = 0.0
            st.session_state["app_mode"] = "Library & Study View"
            st.success(f"Study Pack ready for **{pack.metadata.title}**!")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed while finalizing live lecture: {exc}")
        return

    st.divider()
    _render_live_feed(session)