"""Unit tests for LiveLectureSession lifecycle (headless, mocked Whisper)."""

import time
import wave
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config import Settings
from eduscribe.live.session import SAMPLE_RATE, LiveLectureSession


class _FakeWhisper:
    def __init__(self, *args, **kwargs):
        self.calls = 0

    def transcribe(self, audio, **kwargs):
        self.calls += 1
        words = [
            SimpleNamespace(start=0.0, end=0.5, word="Hello"),
            SimpleNamespace(start=0.5, end=1.0, word="class."),
        ]
        return [SimpleNamespace(start=0.0, end=1.0, text="Hello class.", words=words)], SimpleNamespace(duration=1.0)


def test_live_session_record_pause_bookmark_finalize(tmp_path):
    settings = Settings(
        data_dir=tmp_path / "data",
        lectures_dir=tmp_path / "data" / "lectures",
        db_path=tmp_path / "data" / "eduscribe.db",
        fonts_dir=tmp_path / "fonts",
        device="cpu",
        live_step_seconds=0.15,
        live_silence_flush_seconds=0.5,
    )
    settings.ensure_dirs()

    with patch("faster_whisper.WhisperModel", _FakeWhisper):
        sess = LiveLectureSession(settings, session_id="test_sess_01")
        sess.start(title="Unit Test Live", whisper_model="base", live_bn=False, open_mic_stream=False)

        # Feed 1.2s of active speech-like sine tone
        t = np.linspace(0, 1.2, int(SAMPLE_RATE * 1.2), endpoint=False, dtype=np.float32)
        tone = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
        sess.feed_audio_block(tone)
        time.sleep(0.55)

        bm = sess.add_bookmark("Key formula here")
        assert bm.note == "Key formula here"

        sess.pause()
        assert sess.snapshot().status == "paused"
        # Audio fed while paused must be ignored
        sess.feed_audio_block(tone)
        sess.resume()
        assert sess.snapshot().status == "recording"

        # Let second pass agree on words
        time.sleep(0.45)
        wav_path, segs, bms = sess.stop_and_finalize()

    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        dur = wf.getnframes() / float(wf.getframerate())
    assert 1.1 <= dur <= 1.3  # Paused audio excluded
    assert len(bms) == 1
    assert any("Hello class." in s.text for s in segs)
    assert sess.jsonl_path.exists()
    assert sess.bookmarks_path.exists()