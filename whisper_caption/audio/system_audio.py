from __future__ import annotations

from typing import Optional

import sounddevice as sd


def list_output_devices() -> list[dict]:
    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_output_channels", 0) > 0:
            devices.append({"index": idx, "name": dev["name"], "channels": dev["max_output_channels"]})
    return devices


def default_output_device_index() -> Optional[int]:
    default_pair = sd.default.device
    if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 2:
        return int(default_pair[1])
    return None


def open_loopback_stream(callback, sample_rate: int, blocksize: int, device_index: Optional[int] = None):
    selected = device_index if device_index is not None else default_output_device_index()
    if selected is None:
        raise RuntimeError("No default output device found for WASAPI loopback")

    device_info = sd.query_devices(selected)
    channels = int(max(1, min(2, device_info.get("max_output_channels", 1))))
    extra = sd.WasapiSettings(loopback=True)
    return sd.InputStream(
        samplerate=sample_rate,
        channels=channels,
        dtype="float32",
        blocksize=blocksize,
        device=selected,
        callback=callback,
        extra_settings=extra,
    )
