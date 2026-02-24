from __future__ import annotations

import numpy as np


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64) + 1e-12))


def apply_light_agc(audio: np.ndarray, target_rms: float, max_gain: float) -> np.ndarray:
    x = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    current = _rms(x)
    if current <= 1e-8:
        return x
    gain = min(max(target_rms / current, 1.0), max_gain)
    y = x * gain
    np.clip(y, -1.0, 1.0, out=y)
    return y
