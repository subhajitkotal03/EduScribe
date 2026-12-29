"""Real-time dominant-voice focus filter (keeps loudest speaker, suppresses quiet chatter/noise)."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

FOCUS_MODES: dict[str, dict[str, float]] = {
    "relaxed": {"dominance_ratio": 0.25, "snr_mult": 2.2, "min_rms": 0.006},
    "balanced": {"dominance_ratio": 0.42, "snr_mult": 3.0, "min_rms": 0.009},
    "strict": {"dominance_ratio": 0.58, "snr_mult": 3.8, "min_rms": 0.013},
}


class DominantVoiceGate:
    """Adaptive vocal-band gate that listens to the loudest foreground speaker."""

    def __init__(
        self,
        sample_rate: int = 16000,
        mode: str = "balanced",
        enabled: bool = True,
        hangover_seconds: float = 0.40,
        background_gain: float = 0.0,
        target_rms: float = 0.11,
        max_agc_gain: float = 4.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.enabled = enabled
        self.hangover_seconds = hangover_seconds
        self.background_gain = background_gain
        self.target_rms = target_rms
        self.max_agc_gain = max_agc_gain

        cfg = FOCUS_MODES.get(mode.lower(), FOCUS_MODES["balanced"])
        self.dominance_ratio = cfg["dominance_ratio"]
        self.snr_mult = cfg["snr_mult"]
        self.min_rms = cfg["min_rms"]

        nyq = 0.5 * sample_rate
        low = max(0.01, min(120.0 / nyq, 0.9))
        high = max(low + 0.05, min(4000.0 / nyq, 0.95))
        self._sos = butter(4, [low, high], btype="bandpass", output="sos")
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        self.noise_floor_rms: float = 0.004
        self.dominant_peak_rms: float = 0.0
        self._hangover_remaining: float = 0.0
        self._prev_gain: float = 0.0
        self.last_state: str = "silent"
        self.last_rms: float = 0.0
        self.last_threshold: float = self.min_rms

    def process(self, block: np.ndarray) -> tuple[np.ndarray, bool, float, str]:
        """Return (processed_float32, is_dominant_speech, vocal_rms, voice_state)."""
        arr = np.asarray(block, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr, False, 0.0, "silent"
        dur_sec = arr.size / float(self.sample_rate)

        if not self.enabled:
            rms = float(np.sqrt(np.mean(arr * arr)))
            is_speech = rms >= 0.006
            state = "dominant" if is_speech else "silent"
            self.last_rms = rms
            self.last_state = state
            return arr, is_speech, rms, state

        filtered, self._zi = sosfilt(self._sos, arr.astype(np.float64), zi=self._zi)
        filtered = filtered.astype(np.float32)
        vocal_rms = float(np.sqrt(np.mean(filtered * filtered)))
        self.last_rms = vocal_rms

        if vocal_rms < self.noise_floor_rms:
            self.noise_floor_rms = 0.80 * self.noise_floor_rms + 0.20 * vocal_rms
        elif vocal_rms < max(self.min_rms * 1.5, self.noise_floor_rms * 2.0):
            self.noise_floor_rms = 0.96 * self.noise_floor_rms + 0.04 * vocal_rms

        noise_gate = max(self.min_rms, self.noise_floor_rms * self.snr_mult)
        decay = float(np.exp(-dur_sec / 20.0))
        if vocal_rms > self.dominant_peak_rms:
            self.dominant_peak_rms = 0.35 * self.dominant_peak_rms + 0.65 * vocal_rms
        elif self.dominant_peak_rms > 0.0:
            self.dominant_peak_rms = max(self.min_rms, self.dominant_peak_rms * decay)

        dominance_gate = self.dominant_peak_rms * self.dominance_ratio
        threshold = max(noise_gate, dominance_gate)
        self.last_threshold = threshold

        if vocal_rms >= threshold:
            is_dominant = True
            self._hangover_remaining = self.hangover_seconds
            state = "dominant"
        elif self._hangover_remaining > 0.0:
            is_dominant = True
            self._hangover_remaining = max(0.0, self._hangover_remaining - dur_sec)
            state = "dominant"
        elif vocal_rms >= max(self.min_rms * 0.65, self.noise_floor_rms * 1.4):
            is_dominant = False
            state = "suppressed"
        else:
            is_dominant = False
            state = "silent"

        self.last_state = state

        if is_dominant and vocal_rms > 1e-5:
            desired_gain = min(self.max_agc_gain, max(0.6, self.target_rms / max(vocal_rms, 0.015)))
        else:
            desired_gain = self.background_gain

        ramp_len = min(filtered.size, int(0.02 * self.sample_rate))
        if ramp_len > 0:
            gains = np.full(filtered.size, desired_gain, dtype=np.float32)
            gains[:ramp_len] = np.linspace(self._prev_gain, desired_gain, ramp_len, dtype=np.float32)
            out = filtered * gains
        else:
            out = filtered * desired_gain

        self._prev_gain = desired_gain
        return np.clip(out, -0.98, 0.98).astype(np.float32), is_dominant, vocal_rms, state