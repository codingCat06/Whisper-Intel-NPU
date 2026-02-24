from __future__ import annotations

from typing import Optional

import sounddevice as sd


def list_input_devices() -> list[dict]:
    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            devices.append({"index": idx, "name": dev["name"], "channels": dev["max_input_channels"]})
    return devices


def open_mic_stream(callback, sample_rate: int, blocksize: int, device_index: Optional[int] = None):
    return sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        device=device_index,
        callback=callback,
    )
