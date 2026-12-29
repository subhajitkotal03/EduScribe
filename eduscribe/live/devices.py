"""Cross-platform microphone / virtual audio input discovery via sounddevice."""

from __future__ import annotations

VIRTUAL_KEYWORDS = ("virtual", "audiorelay", "stereo mix", "cable", "loopback", "vb-audio")
PREFERRED_APIS = ("mme", "windows directsound", "windows wasapi", "core audio", "alsa", "pulseaudio")
SKIP_APIS = ("wdm-ks",)
SKIP_NAMES = ("microsoft sound mapper", "primary sound capture driver", "pc speaker")


def refresh_audio_devices() -> None:
    """Re-initialize PortAudio device table to clear stale indices after sleep/unplug."""
    try:
        import sounddevice as sd

        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def _usable_sample_rate(device_index: int, default_sr: int, prefer_sr: int = 16000) -> int | None:
    """Return a validated capture sample rate (preferring 16 kHz, else native rate)."""
    import sounddevice as sd

    for sr in (prefer_sr, default_sr, 48000, 44100):
        if sr <= 0:
            continue
        try:
            sd.check_input_settings(device=device_index, channels=1, dtype="float32", samplerate=sr)
            return int(sr)
        except Exception:
            continue
    return None


def list_input_devices(refresh: bool = False) -> list[dict]:
    """Return verified, usable audio input devices sorted with real mics first."""
    try:
        import sounddevice as sd
    except ImportError:
        return []

    if refresh:
        refresh_audio_devices()

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    raw_default = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device

    results: list[dict] = []
    seen_labels: set[str] = set()
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        api_idx = int(dev.get("hostapi", 0))
        api_name = str(hostapis[api_idx].get("name", "")) if 0 <= api_idx < len(hostapis) else ""
        api_lower = api_name.lower()
        if any(bad in api_lower for bad in SKIP_APIS):
            continue

        name = str(dev.get("name", f"Input {idx}")).strip()
        name_lower = name.lower()
        if any(skip in name_lower for skip in SKIP_NAMES):
            continue

        default_sr = int(dev.get("default_samplerate", 16000) or 16000)
        usable_sr = _usable_sample_rate(idx, default_sr, prefer_sr=16000)
        if usable_sr is None:
            continue

        # Deduplicate identical physical mics across MME/DirectSound/WASAPI, preferring MME/DirectSound
        base_key = name_lower[:24]
        is_virtual = any(kw in name_lower for kw in VIRTUAL_KEYWORDS)
        if base_key in seen_labels:
            continue
        seen_labels.add(base_key)

        api_rank = 0
        for r, pref in enumerate(PREFERRED_APIS):
            if pref in api_lower:
                api_rank = r
                break

        results.append(
            {
                "index": idx,
                "name": name,
                "host_api": api_name,
                "api_rank": api_rank,
                "channels": int(dev.get("max_input_channels", 1)),
                "sample_rate": usable_sr,
                "default_sample_rate": default_sr,
                "is_default": idx == raw_default,
                "is_virtual": is_virtual,
            }
        )

    # Sort real physical mics first, preferring MME/DirectSound (16 kHz native), then virtual mics
    results.sort(key=lambda d: (d["is_virtual"], d["api_rank"], not d["is_default"], d["index"]))
    return results