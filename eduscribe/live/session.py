"""Thread-safe LiveLectureSession controller with dominant-voice focus & fluent streaming."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np

from config import Settings
from eduscribe.live.streaming import LocalAgreementStabilizer, WordItem, build_rolling_prompt
from eduscribe.live.voice_focus import DominantVoiceGate
from eduscribe.schemas import LectureBookmark, LiveSnapshot, TranscriptSegment
from eduscribe.storage import atomic_write_json
from eduscribe.vram import release_gpu_memory

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16000


class LiveLectureSession:
    """Captures microphone audio, focuses on the loudest voice, and streams fluent Whisper text."""

    def __init__(self, settings: Settings, session_id: str | None = None) -> None:
        self.settings = settings
        self.session_id = session_id or time.strftime("live_%Y%m%d_%H%M%S")
        self.session_dir = self.settings.data_dir / "live_sessions" / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.wav_path = self.session_dir / "live_recording.wav"
        self.jsonl_path = self.session_dir / "live_transcript.jsonl"
        self.bookmarks_path = self.session_dir / "bookmarks.json"

        self.title: str = f"Live Lecture {time.strftime('%Y-%m-%d %H:%M')}"
        self.whisper_model_name: str = settings.live_whisper_model
        self.live_bn_enabled: bool = settings.live_enable_bn_captions
        self.live_bn_backend: str | None = None
        self.active_device_name: str = ""
        self._capture_sample_rate: int = SAMPLE_RATE

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._bn_queue: queue.Queue[int] = queue.Queue()

        self._stream = None
        self._wav_file: wave.Wave_write | None = None
        self._worker_thread: threading.Thread | None = None
        self._bn_thread: threading.Thread | None = None
        self._whisper_model = None
        self._translator = None

        self._status: str = "idle"
        self._paused: bool = False
        self._total_samples_recorded: int = 0
        self._rms_level: float = 0.0
        self._voice_state: str = "silent"
        self._provisional_text: str = ""
        self._error_message: str | None = None
        self._committed: list[TranscriptSegment] = []
        self._bookmarks: list[LectureBookmark] = []
        self._stabilizer = LocalAgreementStabilizer()
        self._voice_gate = DominantVoiceGate(sample_rate=SAMPLE_RATE, mode="balanced", enabled=True)

        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_offset_sec: float = 0.0
        self._last_speech_sec: float = 0.0
        self._buffer_has_speech: bool = False

    def start(
        self,
        title: str | None = None,
        device_index: int | None = None,
        whisper_model: str | None = None,
        live_bn: bool = False,
        focus_loudest_voice: bool = True,
        focus_mode: str = "balanced",
        open_mic_stream: bool = True,
    ) -> None:
        if self._status == "recording":
            return
        if title and title.strip():
            self.title = title.strip()
        self.whisper_model_name = whisper_model or self.settings.live_whisper_model
        self.live_bn_enabled = live_bn
        self._voice_gate = DominantVoiceGate(sample_rate=SAMPLE_RATE, mode=focus_mode, enabled=focus_loudest_voice)

        self._stop_event.clear()
        self._paused = False
        self._error_message = None

        self._wav_file = wave.open(str(self.wav_path), "wb")
        self._wav_file.setnchannels(1)
        self._wav_file.setsampwidth(2)
        self._wav_file.setframerate(SAMPLE_RATE)

        if open_mic_stream:
            self._open_mic_stream_with_fallback(device_index)

        from eduscribe.hub import load_whisper_fast

        device = self.settings.resolve_device()
        cpu_threads = max(2, min(8, (os.cpu_count() or 4) // 2))
        try:
            self._whisper_model = load_whisper_fast(
                self.whisper_model_name, device=device, compute_type="int8", cpu_threads=cpu_threads
            )
        except Exception:
            self._close_stream()
            raise

        with self._lock:
            self._status = "recording"

        if self.live_bn_enabled:
            self._bn_thread = threading.Thread(target=self._bn_worker_loop, daemon=True, name="eduscribe-live-bn")
            self._bn_thread.start()

        self._worker_thread = threading.Thread(target=self._inference_loop, daemon=True, name="eduscribe-live-asr")
        self._worker_thread.start()

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.warning("Error closing audio stream: %s", exc)
            self._stream = None

    def _open_mic_stream_with_fallback(self, requested_index: int | None) -> None:
        import sounddevice as sd

        from eduscribe.live.devices import list_input_devices, refresh_audio_devices

        def _audio_cb(indata, frames, time_info, status) -> None:
            if status:
                logger.debug("Audio callback status: %s", status)
            if not self._paused and not self._stop_event.is_set():
                mono = np.mean(indata, axis=1).astype(np.float32) if indata.ndim == 2 and indata.shape[1] > 1 else indata[:, 0].copy().astype(np.float32)
                self._audio_queue.put(mono)

        def _try_open(dev_idx: int | None, sr: int) -> None:
            block = max(512, int(sr * 0.2))
            stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", blocksize=block, device=dev_idx, callback=_audio_cb)
            stream.start()
            self._stream = stream
            self._capture_sample_rate = int(sr)
            try:
                self.active_device_name = str(sd.query_devices(dev_idx, "input").get("name", f"Device {dev_idx}"))
            except Exception:
                self.active_device_name = f"Device {dev_idx}"

        errors: list[str] = []
        for attempt in range(2):
            if attempt == 1:
                refresh_audio_devices()
            verified = list_input_devices(refresh=False)
            candidates: list[int | None] = [requested_index] if requested_index is not None else []
            candidates.extend(d["index"] for d in verified if d["index"] != requested_index)
            candidates.append(None)

            for idx in candidates:
                rates = [SAMPLE_RATE]
                if idx is not None:
                    try:
                        def_sr = int(sd.query_devices(idx)["default_samplerate"])
                        if def_sr not in rates:
                            rates.append(def_sr)
                    except Exception:
                        pass
                else:
                    rates.extend([44100, 48000])
                for sr in rates:
                    try:
                        _try_open(idx, sr)
                        return
                    except Exception as exc:
                        errors.append(f"dev={idx}@{sr}Hz: {exc}")

        raise RuntimeError(
            "No usable microphone input stream could be opened. "
            "Check Windows Microphone privacy permissions and try selecting 'Microphone Array'. "
            f"Details: {errors[0] if errors else 'no devices found'}"
        )

    def _resample_to_16k(self, mono: np.ndarray) -> np.ndarray:
        sr = self._capture_sample_rate
        if sr == SAMPLE_RATE or mono.size == 0:
            return mono
        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, sr)
        return resample_poly(mono, SAMPLE_RATE // g, sr // g).astype(np.float32)

    def feed_audio_block(self, block: np.ndarray) -> None:
        if not self._paused and not self._stop_event.is_set():
            self._audio_queue.put(np.asarray(block, dtype=np.float32).reshape(-1).copy())

    def pause(self) -> None:
        with self._lock:
            if self._status == "recording":
                self._paused = True
                self._rms_level = 0.0
                self._voice_state = "silent"
                self._status = "paused"

    def resume(self) -> None:
        with self._lock:
            if self._status == "paused":
                self._paused = False
                self._status = "recording"

    def add_bookmark(self, note: str = "Marked important during live lecture") -> LectureBookmark:
        with self._lock:
            ts = round(self._total_samples_recorded / float(SAMPLE_RATE), 2)
            bm = LectureBookmark(id=len(self._bookmarks), timestamp=ts, note=note.strip() or "Important moment")
            self._bookmarks.append(bm)
            atomic_write_json(self.bookmarks_path, [b.model_dump() for b in self._bookmarks])
            return bm

    def snapshot(self) -> LiveSnapshot:
        with self._lock:
            return LiveSnapshot(
                status=self._status,  # type: ignore[arg-type]
                elapsed_seconds=round(self._total_samples_recorded / float(SAMPLE_RATE), 2),
                rms_level=round(float(self._rms_level), 4),
                voice_state=self._voice_state,
                active_device_name=self.active_device_name,
                committed_segments=[s.model_copy() for s in self._committed],
                provisional_text=self._provisional_text,
                bookmarks=[b.model_copy() for b in self._bookmarks],
                live_bn_enabled=self.live_bn_enabled,
                live_bn_backend=self.live_bn_backend,
                error_message=self._error_message,
            )

    def stop_and_finalize(self) -> tuple[Path, list[TranscriptSegment], list[LectureBookmark]]:
        with self._lock:
            self._status = "stopping"
            self._paused = False

        self._close_stream()
        self._capture_sample_rate = SAMPLE_RATE
        self.active_device_name = ""

        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=20.0)
            self._worker_thread = None
        if self._bn_thread is not None:
            self._bn_thread.join(timeout=15.0)
            self._bn_thread = None
        if self._wav_file is not None:
            try:
                self._wav_file.close()
            except Exception:
                pass
            self._wav_file = None

        w_ref, t_ref = self._whisper_model, self._translator
        self._whisper_model = None
        self._translator = None
        release_gpu_memory(w_ref, t_ref)

        with self._lock:
            self._provisional_text = ""
            self._rms_level = 0.0
            self._voice_state = "silent"
            self._status = "completed"
            return self.wav_path, [s.model_copy() for s in self._committed], [b.model_copy() for b in self._bookmarks]

    def _append_wav(self, mono_float32: np.ndarray) -> None:
        if self._wav_file is None or mono_float32.size == 0:
            return
        pcm16 = (np.clip(mono_float32, -1.0, 1.0) * 32767.0).astype(np.int16)
        self._wav_file.writeframes(pcm16.tobytes())
        with self._lock:
            self._total_samples_recorded += int(mono_float32.size)

    def _commit_segments(self, segments: list[TranscriptSegment]) -> None:
        if not segments:
            return
        with self._lock:
            self._committed.extend(segments)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            for seg in segments:
                f.write(json.dumps(seg.model_dump(), ensure_ascii=False) + "\n")
                if self.live_bn_enabled:
                    self._bn_queue.put(seg.id)

    def _drain_audio_queue(self) -> int:
        added = 0
        blocks: list[np.ndarray] = []
        while True:
            try:
                blk = self._audio_queue.get_nowait()
                blocks.append(blk)
                added += int(blk.size)
            except queue.Empty:
                break
        if blocks:
            raw_16k = self._resample_to_16k(np.concatenate(blocks))
            slice_len = int(0.2 * SAMPLE_RATE)
            filtered_parts: list[np.ndarray] = []
            any_dominant = False
            latest_rms = 0.0
            latest_state = "silent"
            for i in range(0, raw_16k.size, slice_len):
                filt, is_dom, v_rms, v_state = self._voice_gate.process(raw_16k[i : i + slice_len])
                filtered_parts.append(filt)
                latest_rms = v_rms
                if is_dom:
                    any_dominant = True
                    latest_state = "dominant"
                elif v_state == "suppressed" and latest_state != "dominant":
                    latest_state = "suppressed"

            focused = np.concatenate(filtered_parts)
            self._append_wav(focused)
            now_sec = self._total_samples_recorded / float(SAMPLE_RATE)
            if any_dominant:
                self._last_speech_sec = now_sec
                self._buffer_has_speech = True
            with self._lock:
                self._rms_level = min(1.0, latest_rms * 8.0)
                self._voice_state = latest_state
            self._buffer = np.concatenate([self._buffer, focused])
        return added

    def _transcribe_buffer(self) -> list[WordItem]:
        if self._whisper_model is None or self._buffer.size < int(0.45 * SAMPLE_RATE):
            return []
        with self._lock:
            prompt = build_rolling_prompt(self._committed, max_words=12)
        raw_segs, _ = self._whisper_model.transcribe(
            self._buffer,
            language=self.settings.whisper_language or None,
            beam_size=2,
            vad_filter=False,
            word_timestamps=True,
            no_speech_threshold=0.55,
            log_prob_threshold=-1.0,
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
        )
        words: list[WordItem] = []
        for seg in raw_segs:
            if getattr(seg, "no_speech_prob", 0.0) > 0.72:
                continue
            if getattr(seg, "words", None):
                for w in seg.words:
                    wt = str(w.word).strip()
                    if wt:
                        words.append((self._buffer_offset_sec + float(w.start), self._buffer_offset_sec + float(w.end), wt))
            elif str(seg.text).strip():
                words.append((self._buffer_offset_sec + float(seg.start), self._buffer_offset_sec + float(seg.end), str(seg.text).strip()))
        return words

    def _trim_buffer_to(self, target_global_sec: float) -> None:
        drop_sec = target_global_sec - self._buffer_offset_sec
        if drop_sec <= 0.1:
            return
        drop_samples = min(self._buffer.size, int(drop_sec * SAMPLE_RATE))
        if drop_samples > 0:
            self._buffer = self._buffer[drop_samples:]
            self._buffer_offset_sec += drop_samples / float(SAMPLE_RATE)
            self._stabilizer.reset_for_trim(self._buffer_offset_sec)

    def _inference_loop(self) -> None:
        last_step_t = 0.0
        step_sec = min(0.75, float(self.settings.live_step_seconds))
        try:
            while not self._stop_event.is_set():
                self._drain_audio_queue()
                if self._paused:
                    time.sleep(0.08)
                    continue
                now_t = time.monotonic()
                if now_t - last_step_t < step_sec:
                    time.sleep(0.06)
                    continue
                last_step_t = now_t

                buf_dur = self._buffer.size / float(SAMPLE_RATE)
                if buf_dur < 0.7:
                    continue
                now_audio_sec = self._total_samples_recorded / float(SAMPLE_RATE)
                silence_dur = now_audio_sec - self._last_speech_sec

                if not self._buffer_has_speech:
                    if buf_dur > 1.2:
                        self._trim_buffer_to(now_audio_sec - 0.5)
                    continue

                words = self._transcribe_buffer()
                if words:
                    emitted, provisional, commit_end = self._stabilizer.update(words)
                    self._commit_segments(emitted)
                    with self._lock:
                        self._provisional_text = provisional
                    if commit_end - self._buffer_offset_sec >= 5.0:
                        self._trim_buffer_to(commit_end)
                    elif buf_dur >= self.settings.live_max_buffer_seconds:
                        flushed = self._stabilizer.flush(reset_cutoff_sec=max(commit_end, self._buffer_offset_sec + 8.0))
                        self._commit_segments(flushed)
                        self._trim_buffer_to(self._stabilizer.last_committed_end)

                if silence_dur >= self.settings.live_silence_flush_seconds and self._buffer.size > 0:
                    flushed = self._stabilizer.flush(reset_cutoff_sec=self._last_speech_sec)
                    self._commit_segments(flushed)
                    with self._lock:
                        self._provisional_text = ""
                    self._buffer = np.zeros(0, dtype=np.float32)
                    self._buffer_offset_sec = now_audio_sec
                    self._stabilizer.prev_hypothesis = []
                    self._buffer_has_speech = False

            self._drain_audio_queue()
            if self._buffer_has_speech and self._buffer.size >= int(0.45 * SAMPLE_RATE):
                words = self._transcribe_buffer()
                if words:
                    emitted, _, _ = self._stabilizer.update(words)
                    self._commit_segments(emitted)
            self._commit_segments(self._stabilizer.flush())
            with self._lock:
                self._provisional_text = ""
        except Exception as exc:
            logger.exception("Live inference error")
            with self._lock:
                self._error_message = str(exc)
                self._status = "error"

    def _bn_worker_loop(self) -> None:
        from eduscribe.stages.translate import _select_translator

        try:
            s = self.settings
            self._translator = _select_translator(
                preferred_backend=s.translation_backend,
                indic_model=s.translation_model,
                nllb_model=s.translation_fallback_model,
                device=s.resolve_device(),
                src_lang=s.src_lang_flores,
                tgt_lang=s.tgt_lang_flores,
                hf_token=s.hf_token,
            )
            self.live_bn_backend = f"{self._translator.backend}:{self._translator.model_name}"
        except Exception as exc:
            logger.warning("Live Bengali translator disabled: %s", exc)
            self.live_bn_backend = f"unavailable ({exc})"
            return

        while not self._stop_event.is_set() or not self._bn_queue.empty():
            seg_ids: list[int] = []
            try:
                seg_ids.append(self._bn_queue.get(timeout=0.25))
            except queue.Empty:
                continue
            while len(seg_ids) < 8:
                try:
                    seg_ids.append(self._bn_queue.get_nowait())
                except queue.Empty:
                    break
            targets = []
            texts = []
            with self._lock:
                for sid in seg_ids:
                    t = next((seg for seg in self._committed if seg.id == sid), None)
                    if t is not None and t.text.strip():
                        targets.append(t)
                        texts.append(t.text)
            if not texts:
                continue
            try:
                bn_outs = self._translator.translate_batch(texts)
                with self._lock:
                    for t, bn_text in zip(targets, bn_outs):
                        t.text_bn = bn_text.strip()
            except Exception as exc:
                logger.warning("Live BN translate batch failed: %s", exc)