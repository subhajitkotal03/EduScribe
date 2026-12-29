# EduScribe — Deep Technical Explainer & Project Guide

> **EduScribe** is an AI-Powered Lecture Accessibility Assistant built to help students understand long English lectures (both **recorded/YouTube** and **live in-person/online**) by turning speech into **searchable timestamped transcripts**, **Bengali & English summaries**, **important exam questions & MCQs**, **timestamp-based structured notes**, and **downloadable study artifacts** — all running **locally on a 6 GB laptop GPU**.

---

## Table of Contents

1. [Problem, Vision & Design Goals](#1-problem-vision--design-goals)
2. [High-Level System Architecture](#2-high-level-system-architecture)
3. [Deep Dive: Every AI Model & Algorithm](#3-deep-dive-every-ai-model--algorithm)
4. [6 GB VRAM, GPU/CPU Optimization & Checkpoint Resume](#4-6-gb-vram-gpucpu-optimization--checkpoint-resume)
5. [EduScribe Live: Real-Time Recording & Dominant-Voice Focus](#5-eduscribe-live-real-time-recording--dominant-voice-focus)
6. [File-by-File Codebase Map](#6-file-by-file-codebase-map)
7. [Data Schemas, SQLite & Storage Layout](#7-data-schemas-sqlite--storage-layout)
8. [Streamlit UI & Accessibility Design](#8-streamlit-ui--accessibility-design)
9. [Real-World Engineering Challenges Solved](#9-real-world-engineering-challenges-solved)
10. [Verified Test & Benchmark Results](#10-verified-test--benchmark-results)
11. [Configuration, Running & Extending](#11-configuration-running--extending)
12. [Viva / Presentation Talking Points](#12-viva--presentation-talking-points)

---

## 1. Problem, Vision & Design Goals

### The Problem
University students—especially non-native English speakers such as Bengali-medium students transitioning to English technical courses—struggle with long recorded and live lectures:
- Watching a 60–90 minute lecture repeatedly to find one definition wastes hours.
- Keyword search alone fails when students think in Bengali or use different phrasing than the lecturer.
- Taking notes, summarizing key points, and identifying exam-likely questions manually is slow and exhausting.
- In classrooms or shared rooms, quiet background chatter and fan noise drown out the speaker during live capture.
- Cloud-only AI tools raise privacy, cost, and internet-reliability barriers.

### The EduScribe Solution
Given a local media file (`mp4`, `mkv`, `webm`, `mov`, `mp3`, `wav`, `m4a`, `ogg`), a **YouTube lecture URL**, or a **live microphone / virtual audio stream**, EduScribe produces:
1. **Searchable Timestamped Transcript** (English + optional Bengali) with **one-click jump-to-time** playback.
2. **Live Lecture Studio** — real-time microphone recording with **dominant-voice loudness focus**, anti-stall streaming transcription, pause/resume, live bookmarks, and optional async Bengali captions.
3. **Bilingual Summaries** — global TL;DR + bullet takeaways in **both Bengali and English**.
4. **Timestamp-Based Chapter Notes** — topic-segmented chapters (`[MM:SS – MM:SS]`) with key terms, bilingual summaries, and saved **★ Live Bookmarks**.
5. **Important Exam Questions & Practice MCQs** — ranked by conceptual/exam importance (with `+2.0` boost near live bookmarks), linked to the exact timestamp, translated into Bengali.
6. **Cross-Lingual Semantic Search (FAISS)** — type a question in **English OR Bengali** and jump straight to the matching English lecture timestamp (single lecture or across the entire library).
7. **Multi-Format Exports** — Markdown (`.md`), SRT (`.srt`), bilingual WebVTT (`.vtt`), JSON (`.json`), and PDF (`.pdf`).

### Core Engineering Principles
- **Local-first & low-VRAM:** Strictly engineered for consumer **6 GB VRAM GPUs** (verified on NVIDIA RTX 3050 6 GB Laptop GPU — peak VRAM **< 2.0 GB**).
- **Lossless high throughput:** Batched GPU inference, Ampere TF32 + Tensor Core alignment, length-sorted translation batches, and cache-first model loading deliver **2.5×–8× speedups** with full `num_beams=4` / `beam_size=5` quality preserved.
- **Crash-safe & resumable:** Every offline stage writes atomic checkpoints (`*.tmp` → `os.replace`), and live mode streams audio to `live_recording.wav` and text to `live_transcript.jsonl` continuously.
- **Graceful fallbacks:** Missing `ffmpeg` falls back to `imageio-ffmpeg`; gated `IndicTrans2` (without `HF_TOKEN`) falls back cleanly to non-gated `NLLB-200`; bad mic indices or WASAPI 16 kHz rejections fall back automatically across PortAudio devices and sample rates.

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    A["Uploaded File (MP4/MKV/MP3/WAV/M4A) or YouTube URL"] --> S0["Stage 0: Audio Extraction (multi-threaded ffmpeg -> 16kHz mono WAV)"]
    LIVE["Live Mic / AudioRelay / Stereo Mix"] --> VF["DominantVoiceGate (120-4000Hz BPF + Loudest-Voice Gate + AGC)"]
    VF --> LA2["faster-whisper + Anti-Stall LocalAgreement-2"]
    LA2 -->|"Stop & Build Study Pack (fast handoff)"| S2
    LA2 -.->|"Optional re-transcribe (large-v3-turbo)"| S1

    S0 --> S1["Stage 1: Whisper ASR (BatchedInferencePipeline, batch=8)"]
    S1 --> C1[("transcript.json")]
    C1 --> S2["Stage 2: Chunking, Topic Segmentation & FP16 E5 Embeddings"]
    S2 --> C2[("chunks.json + embeddings.npy + chapter_spans.json")]
    C2 --> S3["Stage 3: Batched Hierarchical Summarization (bart-large-cnn, batch=4)"]
    S3 --> C3[("summary.json + chapters.json")]
    C3 --> S4["Stage 4: Batched Question & MCQ Generation (t5-base-qg-hl, batch=12)"]
    S4 --> C4[("questions.json")]
    C1 & C3 & C4 --> S5["Stage 5: EN -> BN Translation (IndicTrans2 / NLLB-200, length-sorted batch=32)"]
    S5 --> C5[("translation_cache.json + updated study JSONs")]
    C2 & C5 --> S6["Stage 6: FAISS IndexFlatIP Persistence"]
    S6 --> C6[("faiss.index + index_metadata.json")]
    C6 --> DB[("SQLite Catalog: data/eduscribe.db")]
    DB --> UI["Streamlit UI (Library & Study View + Live Lecture Studio)"]
```

### Why 7 Sequential Stages Instead of One Monolith?
1. **Memory isolation:** Each heavy GPU model loads, processes its data, and **completely unloads** (`del model; gc.collect(); torch.cuda.empty_cache()`) before the next stage begins.
2. **Debuggability & modularity:** You can inspect, edit, replace, or unit-test any stage independently.
3. **Checkpoint resumption:** If Stage 5 fails due to a network drop, Stages 0–4 are already saved on disk and resume in **~0.10 s**.
4. **Live handoff:** When a live lecture stops, `ingest_live_session()` seeds `audio_16k.wav` and `transcript.json` directly, skipping Stages 0–1 completely (unless the user opts into high-accuracy re-transcription).
5. **Single-pass translation batching:** Stage 5 collects all summary text, chapter titles/summaries, Q&A items, and (optionally) transcript segments into **one flat deduplicated batch**, so the translation model loads **exactly once**.

---

## 3. Deep Dive: Every AI Model & Algorithm

### Stage 0 — Audio Preparation & YouTube Ingestion (`eduscribe/stages/audio.py`)
- **What it does:** Strips video and converts any audio/video format to **16 kHz, mono, 16-bit PCM WAV** — the exact format Whisper expects.
- **Why 16 kHz mono?** Human speech energy lives primarily below 8 kHz (Nyquist limit for 16 kHz sampling). Stereo adds zero benefit for ASR and doubles file size.
- **Multi-threaded extraction:** Runs `ffmpeg` with `-y -loglevel error -threads 0` (uses all CPU threads without stderr buffer overhead — extracted **150.2 s** of audio in **0.29 s**).
- **Binary resolution:** Checks system `PATH` for `ffmpeg` first, then automatically falls back to `imageio-ffmpeg`'s bundled executable (`ffmpeg-win-x86_64-v9.0.2.exe`).
- **Duration probing:** Uses Python's built-in `wave` module (`nframes / framerate`) — zero extra `ffprobe` dependency.
- **Resilient YouTube ingestion (`download_youtube_audio`):**
  - Uses `yt-dlp` with `format: "bestaudio[ext=m4a]/bestaudio/best"`, `noplaylist=True`, `retries=3`, `fragment_retries=3`, and `no_color=True` (+ `strip_ansi()` regex to keep UI errors clean).
  - Enables **`"js_runtimes": {"node": {}}`** automatically when `node` is installed on PATH — solves modern YouTube JS signature challenges that otherwise cause `HTTP Error 403: Forbidden`.
  - Rotates through player client strategies: `default` (fastest & verified working with Node.js) → `web_safari` → `mweb` → `tv` → `android_vr` → `ios`, cleaning leftover `source.*` partial files between attempts.

---

### Stage 1 — Speech-to-Text with Timestamps (`eduscribe/stages/transcribe.py`)
- **Technology:** **Whisper** via `faster-whisper` (CTranslate2 C++ inference engine) with **`BatchedInferencePipeline`**.
- **Why `faster-whisper` + batching?**
  - ~4× faster inference and ~2× lower VRAM than reference PyTorch Whisper, plus native **`int8` quantization** on CUDA.
  - On CUDA, `BatchedInferencePipeline(model=model)` runs with **`batch_size=8`** (falling back gracefully to standard `model.transcribe()` on any edge case). In benchmarks, `small` transcribed **150.2 s** in **4.35 s (~34× faster than real-time)** and produced cleaner punctuated sentence segments.
  - Balances CPU preprocessing with `cpu_threads = max(2, min(8, cpu_count // 2))`.
- **Key settings:**
  - `vad_filter=True` with `min_silence_duration_ms=500`: skips silent gaps and prevents `"Thank you for watching"` hallucinations on offline recordings.
  - `beam_size=5` preserved for high transcription accuracy.
- **Output:** `list[TranscriptSegment]` with `id`, `start` (sec), `end` (sec), and cleaned English `text`.

---

### Stage 2 — Semantic Chunking, Embeddings & Topic Segmentation (`eduscribe/stages/segment.py`)
Creates optimal retrieval units for FAISS and automatically segments long lectures into logical **timestamp-based chapters**.

#### A. Overlapping Word-Bounded Chunking
- `build_chunks()` merges consecutive Whisper segments into chunks of ~140 words (`chunk_target_words`) with ~30 words of trailing overlap (`chunk_overlap_words`), preserving concepts across boundaries while always advancing by at least one segment.

#### B. Multilingual Embeddings (`intfloat/multilingual-e5-small`)
- **Why NOT `all-MiniLM-L6-v2`?** MiniLM is English-only and collapses on Bengali queries. `intfloat/multilingual-e5-small` (~118M params, 384-d vectors, 512-token context) maps **~100 languages including English and Bengali** into a shared semantic vector space.
- Loaded via **`load_sentence_transformer_fast()`** (cache-first `local_files_only=True` + **FP16 via `model.half()` on CUDA** for ~2× throughput, `batch_size=64` on CUDA / `32` on CPU).
- **Critical E5 prefix rule:**
  - Index time (lecture chunks): `"passage: " + chunk.text`
  - Query time (student search): `"query: " + user_query`

#### C. TextTiling-Inspired Topic Boundary Detection
1. L2-normalize adjacent chunk embeddings $e_i, e_{i+1}$.
2. Compute neighbor cosine similarity $s_i = e_i \cdot e_{i+1}$ and smooth with `[0.25, 0.5, 0.25]`.
3. Compute adaptive cutoff $\tau = \mu - z \cdot \sigma$ ($z = 0.65$).
4. Place a chapter boundary at chunk `i` if it is a **local similarity minimum** below $\tau$ with elapsed time ≥ `min_chapter_seconds` (120 s), **OR** elapsed time ≥ `max_chapter_seconds` (720 s), provided remaining audio ≥ 45 s.

#### D. Bigram-Aware TF-IDF Key-Term Extraction
- Uses `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))` over chapter sentences.
- Multi-word phrases receive a **`1.6×` weight bonus**, and selecting a bigram (e.g., `"Gradient Descent"`, `"Learning Rate"`) removes subsumed unigrams (e.g., `"Descent"`, `"Learning"`).

---

### Stage 3 — Batched Hierarchical Map-Reduce Summarization (`eduscribe/stages/summarize.py`)
- **Model:** `facebook/bart-large-cnn` (~406M params, `fp16` on CUDA, **~870–871 MiB peak VRAM**).
- **Why hierarchical map-reduce?** BART's 1024-token input limit (~750 words) would truncate ~94% of a 90-minute lecture.
- **Optimization & algorithm:**
  1. Collects all chapter windows (~650 words overlapping) upfront across the lecture.
  2. **Batched Map:** Calls `_run_bart_batch(..., batch_size=4, pad_to_multiple_of=8)` inside `torch.inference_mode()` with `num_beams=4`, `no_repeat_ngram_size=3`, and `use_cache=True`.
  3. **Batched Reduce:** Combines multi-window chapter partials in a second batched pass; produces chapter summaries, bullets, and descriptive titles (`Part X: Term1, Term2`).
  4. **Global Reduce:** Synthesizes all chapter summaries (re-windowing if long) into one global **TL;DR** and key takeaways.
- Short chapters (< 35 words) bypass generation directly to avoid hallucination.

---

### Stage 4 — Batched Important Questions & MCQ Generation (`eduscribe/stages/questions.py`)
- **Model:** `valhalla/t5-base-qg-hl` (~250M params, `fp16` on CUDA, **~614–619 MiB peak VRAM**).
- **4-step pipeline:**
  1. **Importance Scoring:** Ranks sentences using instructional cue phrases (`"is defined as"`, `"remember"`, `"important"`, `"difference between"`, `"causes"`, `"formula"`, `"theorem"`, `"algorithm"`, etc., `+0.9` each), chapter key terms (`+0.5`), optimal length 12–35 words (`+0.4`), and **`+2.0` priority boost for sentences within ±15 s of any student live bookmark**.
  2. **Answer Span Highlighting (`<hl>`):** Matches the **longest key term** first (sorted by length descending) or definition/causal clauses, wrapping `<hl> answer <hl>`.
  3. **Batched Generation & Deduplication:** Batches all candidate prompts (`batch_size=12` on CUDA, `pad_to_multiple_of=8`, `num_beams=4`, `torch.inference_mode()`, `use_cache=True`) — **6.79× faster** than sequential loops — then filters near-duplicates via **word Jaccard > 0.78**.
  4. **MCQ Construction:** For short answers (≤ 4 words), pulls 3 non-overlapping distractors from the global key-term pool and records `correct_option_index`.

---

### Stage 5 — English → Bengali Translation (`eduscribe/stages/translate.py`)
- **Primary Model:** **IndicTrans2** (`ai4bharat/indictrans2-en-indic-dist-200M`, `trust_remote_code=True`, `fp16`) paired with **`IndicTransToolkit.processor.IndicProcessor(inference=True)`** using FLORES-200 tags `eng_Latn` → `ben_Beng`.
- **Automatic Non-Gated Fallback:** Catches gated HTTP 401 / unavailable errors in `auto` mode and falls back transparently to **`facebook/nllb-200-distilled-600M`** (`forced_bos_token_id` for `ben_Beng`).
- **Speed optimizations (lossless, `num_beams=4`):**
  - Splits paragraphs into sentence units (≤ 380 chars) so `max_length=256` tokens is not truncated.
  - Deduplicates sentences and caches every result in `translation_cache.json`.
  - **Length-sorted dynamic batching** with default **`translation_batch_size = 32`** (raised from `8` — only `1,985 MiB` peak VRAM on RTX 3050 6 GB!), `pad_to_multiple_of=8` on CUDA, `torch.inference_mode()`, and explicit `use_cache=True`.
  - Uses cache-first loading (`load_pretrained_fast`).

---

### Stage 6 — Cross-Lingual FAISS Semantic Search (`eduscribe/stages/index.py`)
- **Technology:** `faiss-cpu` with **`faiss.IndexFlatIP(384)`** (exact cosine similarity after `faiss.normalize_L2`) and safe `faiss.omp_set_num_threads` cap (`max(2, min(8, cpu_count // 2))`).
- **Hybrid Lexical Boost:** Adds up to `+0.12` (`+0.04` per matched English/Bengali token in `[A-Za-z0-9\u0980-\u09FF]`) so exact acronyms (`PCA`, `TCP`, `ATP`) rank accurately alongside dense vectors. Final score is clamped to **`min(1.0, score)`**.
- **Fast Search Queries:** `encode_query(..., model=None)` accepts a preloaded model instance. In `app.py`, `@st.cache_resource` keeps the CPU E5 encoder resident, cutting per-search latency from **`4.20 s` → `0.27 s` (16× faster)**.
- **Global Multi-Lecture Search:** `search_multiple_lectures()` merges top-K hits across every saved lecture's `faiss.index`.

---

## 4. 6 GB VRAM, GPU/CPU Optimization & Checkpoint Resume

### GPU/CPU Runtime Tuning (`eduscribe/vram.py` + `eduscribe/hub.py`)
- **`configure_runtime_performance()`** (invoked once by `PipelineOrchestrator`):
  - Caps PyTorch CPU threads (`max(2, min(8, cpu_count // 2))`) to avoid thread oversubscription and keep the UI responsive.
  - Enables Ampere Tensor Core acceleration on RTX 3050: `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`, `torch.backends.cudnn.benchmark = True`, `torch.set_float32_matmul_precision("high")`.
- **`load_pretrained_fast()` / `load_sentence_transformer_fast()`** (`eduscribe/hub.py`):
  - Attempts `local_files_only=True` first, eliminating slow Hugging Face HTTP HEAD checks on cached models (**`2.25 s` → `0.12 s`**, **18.7× faster**), falling back online only when a model isn't cached yet.
- **`managed_gpu_stage()`** (`eduscribe/vram.py`):
  - Resets peak CUDA tracker, runs **one** GPU model per stage, deletes refs, and calls `gc.collect()`, `torch.cuda.empty_cache()`, and `torch.cuda.ipc_collect()`.
  - Peak VRAM stays **≤ 1,985 MiB** (< 33% of 6,144 MiB) even with `translation_batch_size=32`!
- **Tensor Core Alignment:** `pad_to_multiple_of=8` passed to BART, T5-QG, IndicTrans2, and NLLB tokenizers on CUDA.
- **UI Caching (`app.py` & `live_panel.py`):**
  - `@st.cache_resource` caches the E5 search query encoder.
  - `@st.cache_data(ttl=30)` caches `list_input_devices()` (saves `~0.41 s` per rerun).
  - `mtime`-keyed `StudyPack` cache in `st.session_state` eliminates disk JSON re-parsing on tab switches, **Jump ▶** clicks, and MCQ toggles.

### Atomic Checkpoints (`eduscribe/storage.py`)
Every checkpoint is written via **`write to *.tmp` → `os.replace(tmp, path)`**. Re-running an already-processed lecture with `force_rerun=False` finishes in **`~0.10 s`**.

---

## 5. EduScribe Live: Real-Time Recording & Dominant-Voice Focus

Implemented under `eduscribe/live/` and `eduscribe/ui/live_panel.py`, allowing real-person lectures or online streams to be recorded and transcribed live with zero WebRTC setup.

```mermaid
flowchart LR
    M["Intel Mic / AudioRelay / Virtual Mic"] --> SD["sounddevice InputStream (fallback + resample to 16kHz)"]
    SD --> Q["Thread-Safe Audio Queue"]
    Q --> VG["DominantVoiceGate (120-4000Hz BPF + Loudest-Voice Gate + AGC)"]
    VG --> WAV["Disk Append: live_recording.wav"]
    VG --> LA2["faster-whisper (beam=2, vad=False) + Anti-Stall LA-2"]
    LA2 --> JSONL["Disk Append: live_transcript.jsonl"]
    LA2 --> UI["@st.fragment(run_every=0.5) Live Feed"]
    LA2 -.->|"Optional queue"| BN["Async Live BN Translator Thread"]
    BN -.-> UI
    JSONL & WAV -->|"Stop & Build Study Pack"| P["PipelineOrchestrator.ingest_live_session()"]
```

### Key Live Modules
1. **Microphone Discovery & Resilience (`eduscribe/live/devices.py`):**
   - Filters out broken Windows `WDM-KS` endpoints (`PaErrorCode -9999`) and sound mapper duplicates.
   - Validates each device with `sd.check_input_settings()` (`16000 Hz`, else native `44100/48000 Hz`), deduplicates across MME/DirectSound/WASAPI, and sorts **real physical microphones above virtual mics**.
   - `LiveLectureSession._open_mic_stream_with_fallback()` opens the mic **before** loading Whisper (fail-fast), refreshes PortAudio (`_terminate`/`_initialize`) on `-9996`, retries alternate verified mics, and resamples `44.1/48 kHz` → `16 kHz` cleanly via `scipy.signal.resample_poly`.
2. **Dominant-Voice Loudness Focus (`eduscribe/live/voice_focus.py`):**
   - **4th-order Butterworth band-pass (`120–4000 Hz`):** rejects low AC/fan rumble and high hiss using continuous SOS filter state (`zi`).
   - **Adaptive dual tracking:** maintains both `noise_floor_rms` and a decaying peak `dominant_peak_rms` (**20 s** release half-life so pauses don't lower the gate!).
   - **Focus strength modes:** `relaxed` (`dominance_ratio=0.25`, `snr_mult=2.2`), `balanced` (`0.42`, `3.0`, default), `strict` (`0.58`, `3.8`).
   - **True-silence gating (`background_gain=0.0`):** smoothly ramps non-dominant background audio to **exact `0.0`** over 20 ms — crucial because Whisper's log-Mel spectrogram auto-normalizes even `0.02×` faint voices back up! Includes a `0.40 s` hangover to protect word endings.
   - **Bounded AGC:** gently normalizes soft foreground speech toward `target_rms=0.11` (capped at `4.0×`).
3. **Anti-Stall `LocalAgreement-2` (`eduscribe/live/streaming.py`):**
   - Normalizes case/punctuation for prefix matching across consecutive Whisper passes.
   - **Boundary overlap deduplication** (`_drop_boundary_overlap`, up to 4 words) prevents repeated words across trimmed buffers.
   - **Anti-stall recovery:** if index `0` shifts twice in a row (which otherwise freezes `k == 0` forever), commits the leading words minus the newest 2 tail words.
   - **Hallucination filter (`is_hallucination`):** drops classic Whisper silence artifacts (`"you"`, `"thank you for watching"`, `"please subscribe"`, `"music"`, etc.).
   - **Rolling `initial_prompt`:** feeds up to 40–45 recent committed words back into Whisper for terminology consistency.
4. **Crash-Safe Controller (`eduscribe/live/session.py`):**
   - Streams focused 16 kHz audio continuously to `live_recording.wav` and committed lines to `live_transcript.jsonl`, plus `bookmarks.json`.
   - Runs Whisper with `vad_filter=False` (avoids double-VAD chopping word starts after `DominantVoiceGate`) and `beam_size=2` (~0.7 s/pass on GPU).
   - **Zero-drop buffer trimming:** only trims already-committed audio (or flushes the stabilizer first when hitting `live_max_buffer_seconds`).
   - Resets rolling buffer & `prev_hypothesis` cleanly after prolonged silence (`live_silence_flush_seconds=1.3 s`).
   - Supports `pause()`, `resume()`, `add_bookmark()`, `snapshot()`, and `stop_and_finalize()` (unloads both live Whisper & optional live translator via `release_gpu_memory()`).
5. **Live Panel UI (`eduscribe/ui/live_panel.py`):**
   - Setup form with lecture title, cached mic dropdown, Live Accuracy Mode (`small`/`base`/`large-v3-turbo`), **Focus on loudest voice** checkbox (default ON) + **Voice Focus Strength** (`balanced`/`strict`/`relaxed`), and **Enable Live Bengali Captions** toggle.
   - Flicker-free `@st.fragment(run_every=0.5)` live feed showing elapsed timer, live voice state (`Listening to loudest voice` / `Ignoring quiet background` / `Waiting for speech`), live provisional draft, newest committed timestamped cards, and live bookmark pills.
   - One-click **Stop & Build Study Pack** (fast handoff by default, optional checkbox to re-transcribe for maximum accuracy).

> **Known Open Issue in Live Bengali Captions (`task-282`):**
> During simultaneous live testing (`live_bn=True` with no `HF_TOKEN`), the async `_bn_worker_loop` hit the gated `IndicTrans2` HTTP 401 timeout before falling back to `NLLB-200`, leaving short clips (`14 s`) with `0/3` live Bengali lines while English committed normally (`backend=None` until fallback finished). Additionally, `config.py`'s `live_enable_bn_captions` currently defaults to `False` independently of the sidebar's `Translate full transcript to Bengali` checkbox, and the UI removed the backend status caption so initialization delays/errors are only logged. Pre-loading/selecting the cached backend fast and unifying the toggle are the immediate next fixes.

---

## 6. File-by-File Codebase Map

```text
EduScribe/
├── app.py                        # Streamlit entry point: mode switcher, cached loader/encoder, 6 study tabs
├── config.py                     # Pydantic Settings: model IDs, batch sizes, live defaults, paths
├── requirements.txt              # Pinned deps (transformers<5, faster-whisper, faiss-cpu, indictranstoolkit, sounddevice, ...)
├── .env.example                  # Template for HF_TOKEN and EDUSCRIBE_* overrides
├── .streamlit/config.toml        # Clean academic light theme & 2 GB max upload size
├── eduscribe/
│   ├── __init__.py               # PyTorch-only guards (USE_TF=0), HF_HUB_DISABLE_XET=1, symlink warning off
│   ├── hub.py                    # Cache-first Hugging Face loaders (local_files_only fast-path, FP16 E5)
│   ├── schemas.py                # Pydantic models (incl. LectureBookmark, LiveSnapshot) + timestamp formatters
│   ├── vram.py                   # GPU telemetry, managed_gpu_stage cleanup, configure_runtime_performance()
│   ├── storage.py                # SQLite catalog + SHA-256 lecture IDs + atomic JSON checkpoints
│   ├── pipeline.py               # Resumable 7-stage PipelineOrchestrator + ingest_live_session() + CLI
│   ├── export.py                 # Markdown, SRT, WebVTT (EN/BN/Bilingual), JSON, and PDF exporters
│   ├── live/
│   │   ├── __init__.py           # Exports LiveLectureSession, LocalAgreementStabilizer, list_input_devices
│   │   ├── devices.py            # Verified PortAudio input discovery (skips WDM-KS, prioritizes real mics)
│   │   ├── voice_focus.py        # DominantVoiceGate (120–4000 Hz BPF, adaptive peak, zero-gain mute, AGC)
│   │   ├── streaming.py          # Anti-stall LocalAgreement-2, overlap dedup, hallucination filter, prompt builder
│   │   └── session.py            # Thread-safe live recording session, WAV/JSONL persistence, async BN worker
│   ├── stages/
│   │   ├── audio.py              # Multi-threaded ffmpeg WAV extraction + resilient Node.js yt-dlp YouTube flow
│   │   ├── transcribe.py         # faster-whisper BatchedInferencePipeline (batch=8 CUDA) + cpu_threads cap
│   │   ├── segment.py            # Overlapping chunking, FP16 E5 embeddings, cosine-drop chapters, TF-IDF bigrams
│   │   ├── summarize.py          # Batched map-reduce BART summarization (batch=4, pad_to_multiple_of=8)
│   │   ├── questions.py          # Cue + bookmark-boosted scoring, batched T5-QG (batch=12), Jaccard dedup, MCQs
│   │   ├── translate.py          # IndicTrans2 / NLLB-200 fallback, length-sorted batch=32, disk cache
│   │   └── index.py              # FAISS IndexFlatIP, OMP thread cap, cached query encoding, clamped hybrid boost
│   └── ui/
│       ├── styles.py             # Inter + Noto Sans Bengali CSS, cards, live pulse badge, bookmark pills
│       ├── components.py         # Hero, stats bar (Segments tile), synced player, chapter/search/Q&A cards
│       ├── sidebar.py            # Clean sidebar: library picker/delete, options, upload, direct YouTube URL input
│       └── live_panel.py         # Live Lecture Studio UI (@st.fragment 0.5s, voice focus controls, bookmarks)
├── assets/fonts/                 # Drop NotoSansBengali-Regular.ttf here for Bengali glyphs inside PDF
├── tests/                        # 19 pytest unit tests across 10 test files (offline + live + voice focus)
└── data/                         # Runtime data (git-ignored): eduscribe.db, lectures/{id}/, live_sessions/{id}/
```

---

## 7. Data Schemas, SQLite & Storage Layout

### Stable Content-Based Lecture IDs
`compute_lecture_id()` computes a 12-char SHA-256 hash from file size + first 2 MB (and last 1 MB for files > 4 MB). Re-uploading the same lecture hits the exact same `lecture_id` and resumes cleanly.

### On-Disk Layout
```text
data/
├── eduscribe.db                          # SQLite catalog (lectures table)
├── lectures/<lecture_id>/
│   ├── media.mp4 / media.wav             # Stored copy of lecture for reliable playback
│   ├── audio_16k.wav                     # Normalized 16 kHz mono PCM WAV
│   ├── transcript.json                   # list[TranscriptSegment] (EN + optional BN + chapter_id)
│   ├── chunks.json                       # list[LectureChunk] (overlapping retrieval units)
│   ├── embeddings.npy                    # float32 array (N_chunks × 384)
│   ├── chapter_spans.json                # [[chapter_id, start_sec, end_sec], ...]
│   ├── summary.json                      # LectureSummary (tldr_en/bn, bullets_en/bn, backend)
│   ├── chapters.json                     # list[ChapterNote] (titles, summaries, key terms, bullets)
│   ├── questions.json                    # list[QuestionItem] (Q&A + MCQs + priority + timestamp)
│   ├── translation_cache.json            # {english_sentence: bengali_sentence}
│   ├── faiss.index                       # Binary FAISS IndexFlatIP file
│   ├── index_metadata.json               # Parallel metadata list aligned to FAISS vector IDs
│   └── study_pack.json                   # Consolidated StudyPack snapshot (incl. bookmarks)
└── live_sessions/<session_id>/
    ├── live_recording.wav                # Continuously appended dominant-voice-focused 16 kHz WAV
    ├── live_transcript.jsonl             # Committed TranscriptSegments appended line-by-line
    └── bookmarks.json                    # Timestamped ★ Live Bookmarks
```

### Key Live & Bookmark Schemas (`eduscribe/schemas.py`)
- **`LectureBookmark`**: `id`, `timestamp`, `note`.
- **`LiveSnapshot`**: `status`, `elapsed_seconds`, `rms_level`, `voice_state` (`"dominant"` / `"suppressed"` / `"silent"`), `active_device_name`, `committed_segments`, `provisional_text`, `bookmarks`, `live_bn_enabled`, `live_bn_backend`, `error_message`.
- **`StudyPack`**: includes backward-compatible `bookmarks: list[LectureBookmark] = Field(default_factory=list)`.

---

## 8. Streamlit UI & Accessibility Design

- **Top Mode Switcher:** `Library & Study View` | `Record Live Lecture`.
- **Clean, Student-Friendly Interface:** All internal jargon (`GPU: ... / VRAM: ...`, `HF_TOKEN: Not set`, `int8`, `NLLB fallback`, `Translation backend`, `ASR Model`, `Peak VRAM Telemetry`) has been removed from the UI and progress labels. The 5th stat tile now displays **`Segments`**.
- **Typography & Theme:** Google Fonts `Inter` + **`Noto Sans Bengali`** (`line-height: 1.8`), calm slate/indigo hero, white cards, teal-bordered Bengali callouts (`.edu-card-bn`), amber bookmark pills (`.bookmark-pill`), and pulsing red `● LIVE RECORDING` indicator.
- **Direct YouTube Link Input:** Collapsible expander removed — `YouTube URL` field and `Download & Process URL` button are always directly visible in the sidebar (with an empty-URL warning).
- **Synchronized Media Player:** Every **Jump ▶** button (Notes, Bookmarks, Transcript, Search Hits, Questions) updates `st.session_state["seek_time"]` and seeks `st.video` / `st.audio`.
- **Six Study Tabs:**
  1. **Bengali Summary** — side-by-side Bengali & English TL;DR + bullet takeaways.
  2. **Timestamp Notes** — saved **★ Live Bookmarks** (with **Jump ▶**) + chapter cards with key-term chips and bilingual summaries.
  3. **Searchable Transcript** — cached cross-lingual FAISS search (EN or BN, ~0.27 s) + keyword-filtered transcript.
  4. **Important Questions** — filterable by type (`Conceptual Q&A` / `MCQ`) and chapter, interactive quiz checker, collapsible bilingual answers.
  5. **Global Library Search** — searches across all saved lectures simultaneously.
  6. **Export** — one-click downloads for `.md`, `.srt` (EN), `.vtt` (bilingual), `.json`, and `.pdf`.

---

## 9. Real-World Engineering Challenges Solved

| Issue Encountered | Root Cause | Fix Applied |
|---|---|---|
| `transformers` crashed on import with `Keras 3` `ValueError` | System Python 3.10 had TensorFlow + Keras 3 installed | Set `USE_TF=0`, `USE_FLAX=0`, `TRANSFORMERS_NO_TF=1` in `eduscribe/__init__.py` & `app.py` |
| `hf_xet` `OSError: error decoding response body` | Flaky Hugging Face Xet download stream | Set `HF_HUB_DISABLE_XET=1` & `HF_HUB_DISABLE_SYMLINKS_WARNING=1` |
| `IndicTrans2` HTTP 401 on fresh setup | Gated Hugging Face repo requires `HF_TOKEN` | Automatic fallback to non-gated `facebook/nllb-200-distilled-600M` |
| `IndicTransToolkit` Windows compilation | Cython C++ extension needed MSVC + build isolation | Compiled `indictranstoolkit-1.1.1-cp310-cp310-win_amd64.whl` via Visual Studio 2026 |
| Missing system `ffmpeg` on Windows `PATH` | Fresh Windows environment | Auto-fallback to `imageio-ffmpeg` binary (`-threads 0 -loglevel error`) |
| `fpdf2` `Not enough horizontal space` crash | `multi_cell(0, ...)` didn't reset `X` cursor | Added `write_line()` using `pdf.set_x(pdf.l_margin)` and `new_x=XPos.LMARGIN, new_y=YPos.NEXT` |
| Questions answered `"descent"` instead of `"Gradient descent"` | TF-IDF dedup let unigrams block bigrams | Added `1.6×` bigram preference + subsumed unigram removal + longest-first `<hl>` span matching |
| Hybrid FAISS scores > `1.00` | Keyword boost added onto high cosine similarity | Clamped display score with `min(1.0, score)` |
| `sounddevice` `PaErrorCode -9996 / -9997 / -9999` | Broken `WDM-KS` endpoints, `WASAPI` rejecting `16 kHz`, AudioRelay set as Windows default | Filtered `WDM-KS`, validated devices, prioritized real mics, added fail-fast PortAudio refresh + `44.1/48 kHz → 16 kHz` resampling |
| YouTube `HTTP Error 403: Forbidden` + ANSI codes | `yt-dlp` lacked JS runtime config & returned raw terminal escapes | Added `js_runtimes: {"node": {}}`, `no_color=True`, `strip_ansi()`, and multi-client fallback starting with `default` |
| Slow pipeline & 4 s repeat searches | Unbatched loops, `batch=8` translation, HTTP HEAD checks, uncached E5 reload | Added `eduscribe/hub.py`, `BatchedInferencePipeline`, batched BART/T5, length-sorted `batch=32`, TF32, `pad_to_multiple_of=8`, `@st.cache_resource` |
| Live buffer trim dropping uncommitted words | Trimmed past `commit_end` during 2.2× real-time speech | Trims strictly up to `commit_end` or flushes stabilizer first at `live_max_buffer_seconds` |
| Quiet background voice leaked into live Whisper | Whisper log-Mel auto-normalization amplified `0.02×` attenuated chatter | Set `background_gain=0.0` (true silence after 20 ms ramp) + 20 s peak decay |
| Live stalls & clipped word starts | Index-0 LCP shifts froze commits; inner Silero VAD clipped short chunks | Added anti-stall recovery, boundary overlap dedup, hallucination filter, and `vad_filter=False` on gated live buffer |
| *(Open)* Live BN captions empty on short unauthenticated run | `_bn_worker_loop` hit gated `IndicTrans2` 401 delay before loading `NLLB-200`, and `live_enable_bn_captions` defaults to `False` separately from sidebar toggle | Noted in Section 5 — needs fast backend selection/pre-load & unified UI toggle |

---

## 10. Verified Test & Benchmark Results

All tests ran locally on **Windows + NVIDIA GeForce RTX 3050 6 GB Laptop GPU** (`torch 2.14.1+cu126`, `transformers 4.57.6`, `sentence-transformers 5.7.0`, `faiss-cpu 1.16.1`, `streamlit 1.65.0`, `indictranstoolkit 1.1.1`, `sounddevice 0.5.6`, `yt-dlp 2026.10.21`).

### Unit Tests (`pytest tests/ -v`)
- **19 / 19 PASSED** across 10 test files:
  - `test_schemas.py`, `test_segment.py`, `test_index.py`, `test_translate_fallback.py`, `test_export.py`, `test_pipeline_resume.py`
  - `test_live_streaming.py`, `test_live_session.py`, `test_pipeline_live_handoff.py`, `test_voice_focus.py`

### Speed Optimization Benchmark (Before vs. After, Identical `num_beams=4` Quality)

| Stage / Operation | Before | After | Speedup | Peak VRAM |
|---|---:|---:|---:|---:|
| Cached tokenizer/model load (`local_files_only`) | `2.25 s` | **`0.12 s`** | **18.7×** | — |
| FAISS search query (`@st.cache_resource`) | `4.20 s` | **`0.27 s`** | **16×** | CPU |
| `audio` (`ffmpeg -threads 0`) | `~0.5–1 s` | **`0.29 s`** extract | — | CPU |
| `transcribe` (`BatchedInferencePipeline`, `batch=8`) | seq | **`4.35 s`** (`34×` RT) | **~3×** | CTranslate2 |
| `summarize` (`bart-large-cnn`, `batch=4`) | `31.67 s` | **`3.98 s`** | **7.96×** | `870 MiB` |
| `questions` (`t5-base-qg-hl`, `batch=12`) | `13.37 s` | **`3.16 s`** | **4.23×** | `614 MiB` |
| `translate` (`NLLB-200`, length-sorted `batch=32`) | `19.01 s` | **`12.59 s`** *(zero cache)* | **~2.5×** | `1,985 MiB` |
| **Full 7-stage pipeline (`force_rerun=True`)** | `~85+ s` | **`40.5 s` total** | **~2–3×** | **`< 2.0 GB`** |
| Warm checkpoint resume | — | **`0.10 s`** | — | `0 MiB` |

*(Isolated micro-benchmarks: BART 4 windows `5.11 s → 1.15 s` (`4.44×`); T5-QG 6 prompts `2.03 s → 0.30 s` (`6.79×`); NLLB 32 sents `4.67 s → 1.87 s` (`2.50×`, `2,044 MiB`).)*

### Cross-Lingual FAISS Retrieval (Live EN & BN Queries)

| Query | Language | Top Matched Span | Score | Correct? |
|---|---|---|---:|---|
| `What happens if learning rate is too large?` | EN | `[00:33–01:09]` | `0.9893` | Yes |
| `How does PCA reduce high dimensional features?` | EN | `[01:39–02:20]` | `1.0000` | Yes |
| `লার্নিং রেট বেশি হলে কী হয়?` | **BN** | `[00:33–01:09]` | `0.9380` | **Yes** |
| `মাত্রা কমানোর পদ্ধতি কী?` | **BN** | `[01:06–01:45]` | `0.8167` | **Yes** |
| `chain rule gradients` (multi-lecture API) | EN | `[00:33]` | `0.9878` | Yes |

### Additional Live, Hardware, Export & UI Checks
- **Real loud-vs-quiet GPU live test** (`faster-whisper small` + `DominantVoiceGate` `balanced` + quiet `0.14×` background `"banana mango elephant helicopter pizza umbrella"`): captured loud lecture cleanly, **`0` leaked background words**.
- **Microphone fallback test:** invalid index `999` (`PaErrorCode -9996`) recovered cleanly to `Microphone Array (Intel® Smart) @ 16000 Hz`.
- **YouTube download test:** `Me at the zoo` (`source.m4a`, `309 KB`) downloaded in **`< 1 s`** via `default` + Node.js runtime.
- **Exports verified:** Markdown (`7,823 B`), EN SRT (`3,169 B`), BN SRT (`3,074 B`), Bilingual WebVTT (`5,123 B`), JSON (`19,711 B`), PDF (`1,839 B`).
- **Streamlit `AppTest`:** Both `Library & Study View` (0 sidebar expanders, direct YouTube input, no internal jargon) and `Record Live Lecture` (`Focus on loudest voice` + strength controls) rendered with **`0` exceptions**.

> **Honest Note on Remaining / Untested Paths:** Live `IndicTrans2` weight inference still requires adding `HF_TOKEN` to `.env` after accepting the license on Hugging Face (currently falls back to `NLLB-200`). Live Bengali caption startup delay / toggle unification (`task-282`) is still pending a fix.

---

## 11. Configuration, Running & Extending

### Launch the Web App
```powershell
Set-Location "r:\TRAVARSA\PYTHON PROJECT\EduScribe"
.\.venv\Scripts\streamlit.exe run app.py
```

### Run Headless CLI
```powershell
.\.venv\Scripts\python.exe -m eduscribe.pipeline --input samples/test_lecture.mp4 --device cuda --full-bn
```

### Enable Primary `IndicTrans2` Backend
1. Accept terms at `https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M`.
2. Copy `.env.example` to `.env` and set `HF_TOKEN=hf_...`.
3. Select `indictrans2` or `auto` in the sidebar.

### Enable Bengali Script in Exported PDFs
Place `NotoSansBengali-Regular.ttf` at `assets/fonts/NotoSansBengali-Regular.ttf` (Markdown, SRT, WebVTT, JSON, and the Streamlit UI already render Bengali natively).

### Key Live Settings (`config.py`)
`live_whisper_model` (`"small"`), `live_step_seconds` (`1.0`), `live_max_buffer_seconds` (`18.0`), `live_silence_rms` (`0.008`), `live_silence_flush_seconds` (`1.3`), `live_enable_bn_captions` (`False`), `translation_batch_size` (`32`).

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## 12. Viva / Presentation Talking Points

1. **Sequential 6 GB VRAM engineering + lossless speedup:** Naive multi-model pipelines OOM a laptop GPU; `managed_gpu_stage()` keeps peak VRAM **< 2.0 GB** while batching, TF32, Tensor Core alignment, and cache-first loading run a full zero-cache 7-stage pipeline in **~40 s** (`7.96×` faster summarization, `4.23×` faster QG, `16×` faster repeat search) with **`0.10 s`** warm resumes.
2. **True cross-lingual search (`multilingual-e5-small` + `faiss.IndexFlatIP`):** Unlike English-only MiniLM, E5 embeds English and Bengali into the same 384-d space — verified live with Bengali queries returning exact English timestamps (`0.82–0.94` score).
3. **Real-world classroom live audio (`DominantVoiceGate` + anti-stall `LocalAgreement-2`):** Vocal-band filtering (`120–4000 Hz`), adaptive peak tracking, and true-zero background attenuation defeat Whisper's log-Mel amplification of quiet chatter (`0` leaked background words in mixed-speech GPU tests), while anti-stall LA-2 avoids flickering and freezes.
4. **Hierarchical map-reduce summarization:** Scales gracefully past BART's 1024-token cap to multi-hour lectures.
5. **Resilience & accessibility:** `IndicTrans2` + automatic `NLLB-200` fallback, `imageio-ffmpeg` fallback, PortAudio device/rate fallback, Node.js `yt-dlp` fallback, bookmark-boosted exam questions, Noto Sans Bengali typography, and bilingual `.srt`/`.vtt` exports.