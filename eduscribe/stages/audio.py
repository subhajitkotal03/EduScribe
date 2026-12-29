"""Stage 0: Audio extraction, duration probing, and resilient YouTube ingestion."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[mK]")


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal color escape sequences from CLI/library errors."""
    return ANSI_ESCAPE_RE.sub("", text).strip()


def resolve_ffmpeg() -> str:
    """Return path to ffmpeg executable, preferring system PATH then imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except ImportError:
        pass
    raise RuntimeError(
        "ffmpeg not found. Install 'imageio-ffmpeg' (pip install imageio-ffmpeg) "
        "or install ffmpeg on PATH (winget install Gyan.FFmpeg)."
    )


def get_wav_duration(wav_path: Path) -> float:
    """Return duration of a PCM WAV file in seconds."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round(frames / float(rate), 3) if rate > 0 else 0.0


def extract_audio_wav(input_path: Path, output_wav: Path, sample_rate: int = 16000) -> float:
    """Convert audio/video file to 16 kHz mono PCM WAV and return duration in seconds."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input media not found: {input_path}")

    ffmpeg = resolve_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel", "error",
        "-threads", "0",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(output_wav),
    ]
    logger.info("Extracting audio: %s -> %s", input_path.name, output_wav.name)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (code {proc.returncode}): {proc.stderr[-800:]}")

    duration = get_wav_duration(output_wav)
    logger.info("Extracted %.1fs of 16kHz mono audio.", duration)
    return duration


def download_youtube_audio(url: str, output_dir: Path) -> tuple[Path, str]:
    """Download best audio stream from YouTube with Node JS runtime & client fallbacks."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp is not installed. Run: pip install -U yt-dlp") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_dir = str(Path(resolve_ffmpeg()).parent)
    has_node = bool(shutil.which("node"))

    # Try multiple YouTube player clients to bypass intermittent HTTP 403 / SABR restrictions
    client_strategies: list[list[str] | None] = [
        None,  # yt-dlp default strategy with Node.js JS runtime (fastest & verified working)
        ["web_safari"],
        ["mweb"],
        ["tv"],
        ["android_vr"],
        ["ios"],
    ]

    last_err = ""
    for clients in client_strategies:
        # Remove partial files from previous failed attempt
        for leftover in output_dir.glob("source.*"):
            leftover.unlink(missing_ok=True)

        ydl_opts: dict = {
            "format": "bestaudio[ext=m4a]/bestaudio/best",
            "outtmpl": str(output_dir / "source.%(ext)s"),
            "ffmpeg_location": ffmpeg_dir,
            "quiet": True,
            "no_warnings": True,
            "no_color": True,
            "noplaylist": True,
            "retries": 3,
            "fragment_retries": 3,
            "http_headers": {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            },
        }
        if has_node:
            ydl_opts["js_runtimes"] = {"node": {}}
        if clients is not None:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": clients}}

        try:
            logger.info("Attempting YouTube download (player_client=%s, node=%s)", clients or "default", has_node)
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                title = info.get("title") or "YouTube Lecture"
                filename = Path(ydl.prepare_filename(info))
            if filename.exists() and filename.stat().st_size > 0:
                return filename, title
            # Handle merged/renamed extension fallback
            candidates = sorted(output_dir.glob("source.*"), key=lambda p: p.stat().st_size, reverse=True)
            if candidates and candidates[0].stat().st_size > 0:
                return candidates[0], title
        except Exception as exc:
            last_err = strip_ansi(str(exc))
            logger.warning("YouTube client %s failed: %s", clients or "default", last_err)
            continue

    raise RuntimeError(
        f"Unable to download audio from YouTube after trying multiple player clients. "
        f"Last error: {last_err}. "
        f"Try updating yt-dlp ('pip install -U yt-dlp') or uploading the downloaded lecture file directly."
    )