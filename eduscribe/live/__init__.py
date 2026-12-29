"""Real-time microphone capture and streaming transcription for EduScribe Live."""

from eduscribe.live.devices import list_input_devices
from eduscribe.live.session import LiveLectureSession
from eduscribe.live.streaming import LocalAgreementStabilizer, build_rolling_prompt

__all__ = [
    "LiveLectureSession",
    "LocalAgreementStabilizer",
    "build_rolling_prompt",
    "list_input_devices",
]