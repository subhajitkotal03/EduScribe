"""Unit tests for DominantVoiceGate loudness focus and anti-stall LA-2 streaming."""

import numpy as np

from eduscribe.live.streaming import LocalAgreementStabilizer, is_hallucination
from eduscribe.live.voice_focus import DominantVoiceGate


def _tone(freq: float, amp: float, seconds: float = 0.2, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_dominant_voice_gate_keeps_loud_and_suppresses_quiet():
    gate = DominantVoiceGate(sample_rate=16000, mode="balanced", enabled=True, hangover_seconds=0.0)
    # Establish loud dominant speaker (~0.25 amp vocal band 440 Hz)
    loud = _tone(440.0, 0.25, seconds=0.4)
    out_loud, is_dom_loud, _, state_loud = gate.process(loud)
    assert is_dom_loud is True
    assert state_loud == "dominant"
    assert float(np.sqrt(np.mean(out_loud ** 2))) > 0.05

    # Quiet background chatter (~0.04 amp, ~6x quieter than dominant speaker) must be suppressed
    quiet = _tone(500.0, 0.04, seconds=0.4)
    out_quiet, is_dom_quiet, _, state_quiet = gate.process(quiet)
    assert is_dom_quiet is False
    assert state_quiet == "suppressed"
    # Heavily attenuated relative to original
    assert float(np.sqrt(np.mean(out_quiet ** 2))) < 0.005


def test_bandpass_rejects_low_fan_rumble():
    gate = DominantVoiceGate(sample_rate=16000, mode="balanced", enabled=True, hangover_seconds=0.0)
    rumble = _tone(40.0, 0.12, seconds=0.4)  # 40 Hz AC/fan hum
    _, is_dom, _, _ = gate.process(rumble)
    assert is_dom is False


def test_hallucination_filter_and_anti_stall():
    assert is_hallucination("Thank you for watching.") is True
    assert is_hallucination("you") is True
    assert is_hallucination("Gradient descent minimizes loss.") is False

    stab = LocalAgreementStabilizer()
    # Pass 1
    stab.update([(0.0, 0.3, "Well"), (0.3, 0.7, "gradient"), (0.7, 1.1, "descent"), (1.1, 1.5, "works")])
    # Pass 2 shifts index 0 completely ("So") -> streak=1
    stab.update([(0.0, 0.3, "So"), (0.3, 0.7, "gradient"), (0.7, 1.1, "descent"), (1.1, 1.5, "works")])
    # Pass 3 shifts index 0 again ("And") -> anti-stall commits leading stable words instead of freezing!
    _, _, commit_end = stab.update([(0.0, 0.3, "And"), (0.3, 0.7, "gradient"), (0.7, 1.1, "descent"), (1.1, 1.5, "works")])
    assert commit_end > 0.0