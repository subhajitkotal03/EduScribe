# EduScribe — AI-Powered Lecture Accessibility Assistant

**EduScribe** converts long English lectures (video, audio, or YouTube URLs) into accessible, exam-ready study packages:

- **Searchable Timestamped Transcript** — `faster-whisper` with VAD filtering + cross-lingual **FAISS** search (`intfloat/multilingual-e5-small`) supporting both English and Bengali queries.
- **Bengali & English Summaries** — Hierarchical map-reduce summarization (`facebook/bart-large-cnn`) translated English → Bengali (`eng_Latn` → `ben_Beng`) using **IndicTrans2** (`ai4bharat/indictrans2-en-indic-dist-200M`), with automatic non-gated fallback to `facebook/nllb-200-distilled-600M`.
- **Important Exam Questions & MCQs** — Keyphrase-highlighted question generation (`valhalla/t5-base-qg-hl`) with conceptual Q&A and interactive practice MCQs linked to lecture timestamps.
- **Timestamp-Based Notes** — Embedding similarity drop (TextTiling-style) chapter segmentation with one-click jump-to-time playback.
- **Exports** — Markdown (`.md`), SRT (`.srt`), bilingual WebVTT (`.vtt`), JSON (`.json`), and PDF (`.pdf`).

## Architecture Highlights (Optimized for 6 GB VRAM)

All heavy GPU models run **sequentially** (one model loaded per stage, CUDA cache cleared on exit) with atomic disk checkpoints under `data/lectures/{id}/` so interrupted runs resume automatically without re-transcribing.

## Quickstart (Windows PowerShell)

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Configure Hugging Face token for gated IndicTrans2 model
Copy-Item .env.example .env
# Edit .env and set HF_TOKEN after accepting terms at:
# https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M

# 3. Launch the Streamlit app
streamlit run app.py
```

### Headless CLI

```powershell
.\.venv\Scripts\python.exe -m eduscribe.pipeline --input samples/lecture.mp4 --device cuda
```

### Bengali PDF Font (Optional)

Drop `NotoSansBengali-Regular.ttf` into `assets/fonts/` to render Bengali script inside exported PDF files.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
# EduScribe
