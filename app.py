"""EduScribe — AI-Powered Lecture Accessibility Assistant (Streamlit UI)."""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import html
import logging
import tempfile
from pathlib import Path

import streamlit as st

from config import get_settings
from eduscribe.export import export_json, export_markdown, export_pdf_bytes, export_subtitles
from eduscribe.pipeline import PipelineOrchestrator
from eduscribe.schemas import StageProgress, StudyPack, format_timestamp
from eduscribe.stages.index import encode_query, search_index_dir, search_multiple_lectures
from eduscribe.storage import LectureStore
from eduscribe.ui.components import (
    jump_to,
    render_chapter_card,
    render_hero,
    render_media_player,
    render_question_card,
    render_search_hit,
    render_stats_bar,
)
from eduscribe.ui.live_panel import render_live_studio
from eduscribe.ui.sidebar import render_sidebar
from eduscribe.ui.styles import EDUSCRIBE_CSS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

st.set_page_config(
    page_title="EduScribe — Lecture Accessibility Assistant",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(EDUSCRIBE_CSS, unsafe_allow_html=True)

settings = get_settings()
store = LectureStore(settings.db_path, settings.lectures_dir)
orchestrator = PipelineOrchestrator(settings)

@st.cache_resource(show_spinner=False)
def _get_query_encoder(model_name: str):
    from eduscribe.hub import load_sentence_transformer_fast
    return load_sentence_transformer_fast(model_name, device="cpu")


if "seek_time" not in st.session_state:
    st.session_state["seek_time"] = 0.0

actions = render_sidebar(settings, store)
render_hero()

if "app_mode" not in st.session_state:
    st.session_state["app_mode"] = "Library & Study View"

mode = st.radio(
    "Workspace Mode",
    options=["Library & Study View", "Record Live Lecture"],
    horizontal=True,
    key="app_mode",
    label_visibility="collapsed",
)

if mode == "Record Live Lecture":
    render_live_studio(settings, orchestrator)
    st.stop()

# Handle delete action
if actions["delete_id"]:
    store.delete_lecture(actions["delete_id"])
    st.session_state.pop("active_lecture_id", None)
    st.session_state.pop("_pack_cache_key", None)
    st.session_state.pop("_pack_cache_obj", None)
    st.success("Lecture removed from library.")
    st.rerun()

# Handle upload / YouTube processing
if actions["process_upload"]:
    cfg = actions["process_upload"]
    uploaded = cfg["file"]
    progress_bar = st.progress(0.0, text="Preparing uploaded lecture...")
    status_box = st.empty()

    def _on_progress(p: StageProgress) -> None:
        progress_bar.progress(p.overall_fraction, text=f"[{p.stage_index + 1}/{p.total_stages}] {p.message}")
        status_box.caption(f"Stage: **{p.stage}** &bull; {p.overall_fraction * 100:.0f}% complete")

    try:
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)
        pack = orchestrator.process_lecture(
            source_path=tmp_path,
            title=cfg["title"],
            source_type="upload",
            whisper_model=cfg["whisper_model"],
            translate_full_transcript=cfg["translate_full_transcript"],
            include_mcq=cfg["include_mcq"],
            translation_backend=cfg["translation_backend"],
            force_rerun=cfg["force_rerun"],
            progress_cb=_on_progress,
        )
        tmp_path.unlink(missing_ok=True)
        st.session_state["active_lecture_id"] = pack.metadata.lecture_id
        st.session_state["seek_time"] = 0.0
        st.success(f"Finished processing **{pack.metadata.title}**!")
        st.rerun()
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")

if actions["process_youtube"]:
    cfg = actions["process_youtube"]
    progress_bar = st.progress(0.0, text="Downloading lecture audio from YouTube...")

    def _on_yt_progress(p: StageProgress) -> None:
        progress_bar.progress(p.overall_fraction, text=f"[{p.stage_index + 1}/{p.total_stages}] {p.message}")

    try:
        pack = orchestrator.process_youtube(
            url=cfg["url"],
            title=cfg["title"],
            whisper_model=cfg["whisper_model"],
            translate_full_transcript=cfg["translate_full_transcript"],
            include_mcq=cfg["include_mcq"],
            translation_backend=cfg["translation_backend"],
            force_rerun=cfg["force_rerun"],
            progress_cb=_on_yt_progress,
        )
        st.session_state["active_lecture_id"] = pack.metadata.lecture_id
        st.session_state["seek_time"] = 0.0
        st.success(f"Finished processing **{pack.metadata.title}**!")
        st.rerun()
    except Exception as exc:
        st.error(f"YouTube processing failed: {exc}")

# Load active lecture
active_id = st.session_state.get("active_lecture_id")
def _load_pack_cached(lecture_id: str) -> StudyPack | None:
    sp_path = store.checkpoint_path(lecture_id, "study_pack.json")
    mtime = sp_path.stat().st_mtime if sp_path.exists() else 0.0
    cache_key = f"{lecture_id}:{mtime}"
    if st.session_state.get("_pack_cache_key") == cache_key and "_pack_cache_obj" in st.session_state:
        return st.session_state["_pack_cache_obj"]
    loaded = store.load_study_pack(lecture_id)
    st.session_state["_pack_cache_key"] = cache_key
    st.session_state["_pack_cache_obj"] = loaded
    return loaded


pack: StudyPack | None = _load_pack_cached(active_id) if active_id else None

if not pack:
    st.info(
        "Upload an English lecture audio/video file (or paste a YouTube URL) in the sidebar to generate:\n"
        "- **Searchable timestamped transcript** (English & Bengali semantic search)\n"
        "- **Bengali & English summaries**\n"
        "- **Important exam questions & practice MCQs**\n"
        "- **Timestamp-based chapter notes** with one-click playback jump"
    )
    st.stop()

st.markdown(f"### {html.escape(pack.metadata.title)}")
render_stats_bar(pack)
st.write("")
render_media_player(pack)

tabs = st.tabs(
    [
        "Bengali Summary",
        "Timestamp Notes",
        "Searchable Transcript",
        "Important Questions",
        "Global Library Search",
        "Export",
    ]
)

# ---- Tab 1: Summary ----
with tabs[0]:
    if pack.summary:
        col_bn, col_en = st.columns(2)
        with col_bn:
            st.markdown("#### বাংলা সারসংক্ষেপ (Bengali Summary)")
            st.markdown(
                f'<div class="edu-card-bn"><div class="bn-text">{html.escape(pack.summary.tldr_bn or "Translation not available yet.")}</div></div>',
                unsafe_allow_html=True,
            )
            if len(pack.summary.bullets_bn) > 1:
                st.markdown("**মূল বিষয়বস্তু:**")
                for b in pack.summary.bullets_bn:
                    st.markdown(f'<div class="bn-text">&bull; {html.escape(b)}</div>', unsafe_allow_html=True)
        with col_en:
            st.markdown("#### English Summary")
            st.markdown(f'<div class="edu-card">{html.escape(pack.summary.tldr_en)}</div>', unsafe_allow_html=True)
            if len(pack.summary.bullets_en) > 1:
                st.markdown("**Key Takeaways:**")
                for b in pack.summary.bullets_en:
                    st.markdown(f"- {b}")
    else:
        st.info("Summary has not been generated for this lecture yet.")

# ---- Tab 2: Timestamp-Based Notes ----
with tabs[1]:
    if pack.bookmarks:
        st.markdown("#### ★ Live Bookmarks")
        for bm in pack.bookmarks:
            bl, br = st.columns([5, 1])
            with bl:
                st.markdown(
                    f'<span class="bookmark-pill">★ {format_timestamp(bm.timestamp)}</span> {html.escape(bm.note)}',
                    unsafe_allow_html=True,
                )
            with br:
                st.button(
                    "Jump ▶",
                    key=f"bm_jump_{bm.id}",
                    on_click=jump_to,
                    args=(bm.timestamp,),
                    use_container_width=True,
                )
        st.divider()
    if pack.chapters:
        st.caption(f"{len(pack.chapters)} topic-segmented chapters. Click **Jump ▶** to seek the media player.")
        for ch in pack.chapters:
            render_chapter_card(ch, key_prefix=f"tab2_{pack.metadata.lecture_id}")
    else:
        st.info("No chapter notes available.")

# ---- Tab 3: Searchable Transcript (FAISS Cross-Lingual + Keyword Filter) ----
with tabs[2]:
    st.markdown("#### Semantic Search (English or Bengali via FAISS)")
    q_col, k_col = st.columns([4, 1])
    with q_col:
        sem_query = st.text_input(
            "Ask or search a concept",
            placeholder="Search in English or Bengali...",
            key="sem_query_input",
        )
    with k_col:
        top_k = st.number_input("Top results", min_value=1, max_value=15, value=5)

    if sem_query.strip():
        try:
            with st.spinner("Searching lecture vectors..."):
                qvec = encode_query(sem_query, model=_get_query_encoder(settings.embedding_model))
                hits = search_index_dir(
                    store.lecture_dir(pack.metadata.lecture_id),
                    sem_query,
                    qvec,
                    top_k=int(top_k),
                )
            if hits:
                st.success(f"Found {len(hits)} relevant timestamps:")
                for h in hits:
                    render_search_hit(h, key_prefix="sem_hit")
            else:
                st.warning("No matching chunks found in the FAISS index.")
        except Exception as exc:
            st.error(f"Semantic search error: {exc}")

    st.divider()
    st.markdown("#### Full Timestamped Transcript")
    kw_filter = st.text_input("Filter transcript lines by keyword", placeholder="Type a word or phrase...")
    shown = 0
    for seg in pack.segments:
        if kw_filter.strip():
            needle = kw_filter.lower()
            if needle not in seg.text.lower() and needle not in (seg.text_bn or "").lower():
                continue
        row_l, row_r = st.columns([1, 8])
        with row_l:
            st.button(
                format_timestamp(seg.start),
                key=f"tr_jump_{seg.id}",
                on_click=jump_to,
                args=(seg.start,),
                use_container_width=True,
            )
        with row_r:
            st.write(seg.text)
            if seg.text_bn:
                st.markdown(f'<div class="bn-text" style="color:#0F766E;">{html.escape(seg.text_bn)}</div>', unsafe_allow_html=True)
        shown += 1
        if shown >= 250 and not kw_filter.strip():
            st.info(f"Showing first 250 of {len(pack.segments)} segments. Use search or keyword filter above to narrow down.")
            break

# ---- Tab 4: Important Questions ----
with tabs[3]:
    if pack.questions:
        f1, f2 = st.columns([2, 2])
        with f1:
            q_filter = st.selectbox("Question Type", ["All", "Conceptual Q&A", "MCQ"])
        with f2:
            chap_opts = ["All Chapters"] + [f"Part {c.chapter_id + 1}" for c in pack.chapters]
            c_filter = st.selectbox("Chapter", chap_opts)

        filtered = []
        for q in pack.questions:
            if q_filter == "MCQ" and q.question_type != "mcq":
                continue
            if q_filter == "Conceptual Q&A" and q.question_type != "short_answer":
                continue
            if c_filter != "All Chapters" and f"Part {q.chapter_id + 1}" != c_filter:
                continue
            filtered.append(q)

        st.caption(f"Showing {len(filtered)} of {len(pack.questions)} exam-oriented questions.")
        for i, q in enumerate(filtered, start=1):
            render_question_card(q, i)
    else:
        st.info("No questions were generated for this lecture.")

# ---- Tab 5: Global Library Search ----
with tabs[4]:
    st.markdown("#### Search Across All Saved Lectures")
    g_query = st.text_input("Cross-lecture semantic query (EN or BN)", key="global_query_input")
    if g_query.strip():
        try:
            idx_dirs = [store.lecture_dir(l.lecture_id) for l in store.list_lectures()]
            with st.spinner("Searching across library..."):
                qvec = encode_query(g_query, model=_get_query_encoder(settings.embedding_model))
                g_hits = search_multiple_lectures(idx_dirs, g_query, qvec, top_k=8)
            if g_hits:
                for h in g_hits:
                    render_search_hit(h, key_prefix="global_hit", show_lecture_title=True)
            else:
                st.warning("No cross-lecture matches found.")
        except Exception as exc:
            st.error(f"Global search error: {exc}")

# ---- Tab 6: Export ----
with tabs[5]:
    st.markdown("#### Download Accessible Study Artifacts")
    slug = pack.metadata.lecture_id
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Markdown Study Pack (.md)",
            data=export_markdown(pack).encode("utf-8"),
            file_name=f"eduscribe_{slug}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "Download Subtitles EN (.srt)",
            data=export_subtitles(pack, mode="en", vtt=False).encode("utf-8"),
            file_name=f"eduscribe_{slug}_en.srt",
            mime="text/plain",
            use_container_width=True,
        )
    with e2:
        st.download_button(
            "Download JSON Data (.json)",
            data=export_json(pack).encode("utf-8"),
            file_name=f"eduscribe_{slug}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "Download Bilingual Subtitles (.vtt)",
            data=export_subtitles(pack, mode="bilingual", vtt=True).encode("utf-8"),
            file_name=f"eduscribe_{slug}_bilingual.vtt",
            mime="text/vtt",
            use_container_width=True,
        )
    with e3:
        font_candidate = settings.fonts_dir / "NotoSansBengali-Regular.ttf"
        pdf_bytes = export_pdf_bytes(pack, font_path=font_candidate if font_candidate.exists() else None)
        st.download_button(
            "Download Study Pack (.pdf)",
            data=pdf_bytes,
            file_name=f"eduscribe_{slug}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        if not font_candidate.exists():
            st.caption("Tip: Add `NotoSansBengali-Regular.ttf` to `assets/fonts/` for Bengali glyphs inside PDF.")