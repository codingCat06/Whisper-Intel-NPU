from __future__ import annotations

import time

import numpy as np


class VoiceActivityDetector:
    def __init__(self, threshold_mult: float = 3.0, silence_flush_sec: float = 1.2):
        self.threshold_mult = threshold_mult
        self.silence_flush_sec = silence_flush_sec
        self._noise_floor = 0.003
        self._last_voice_ts = time.monotonic()

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + 1e-12))

    def calibrate(self, chunk: np.ndarray) -> None:
        rms = self._rms(chunk)
        if rms > 1e-6:
            self._noise_floor = max(1e-4, min(rms, 0.05))

    def update(self, chunk: np.ndarray) -> bool:
        rms = self._rms(chunk)
        voice = rms >= self._noise_floor * self.threshold_mult
        if voice:
            self._last_voice_ts = time.monotonic()
        else:
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * rms
        return voice

    def should_flush(self) -> bool:
        return (time.monotonic() - self._last_voice_ts) >= self.silence_flush_sec
