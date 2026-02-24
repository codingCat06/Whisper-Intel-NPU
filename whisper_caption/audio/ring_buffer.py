from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity_samples: int):
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_idx = 0
        self._filled = 0
        self._lock = threading.Lock()

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return

        with self._lock:
            n = x.size
            if n >= self.capacity:
                self._buf[:] = x[-self.capacity :]
                self._write_idx = 0
                self._filled = self.capacity
                return

            end = self._write_idx + n
            if end <= self.capacity:
                self._buf[self._write_idx : end] = x
            else:
                split = self.capacity - self._write_idx
                self._buf[self._write_idx :] = x[:split]
                self._buf[: end - self.capacity] = x[split:]
            self._write_idx = end % self.capacity
            self._filled = min(self.capacity, self._filled + n)

    def get_last(self, n_samples: int) -> np.ndarray:
        with self._lock:
            n = min(int(n_samples), self._filled)
            if n <= 0:
                return np.zeros(0, dtype=np.float32)
            start = (self._write_idx - n) % self.capacity
            if start < self._write_idx:
                return self._buf[start : self._write_idx].copy()
            return np.concatenate([self._buf[start:], self._buf[: self._write_idx]]).copy()
