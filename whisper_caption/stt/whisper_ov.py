from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import openvino_genai

from ..config import DecodeConfig


@dataclass
class WhisperResult:
    text: str


class WhisperOV:
    def __init__(self, model_path: str, device: str, cache_dir: str | None = None):
        kwargs: dict[str, Any] = {}
        if cache_dir:
            kwargs["CACHE_DIR"] = cache_dir
        self.pipeline = openvino_genai.WhisperPipeline(model_path, device, **kwargs)

    def transcribe(self, audio: np.ndarray, cfg: DecodeConfig) -> WhisperResult:
        generation_cfg = self.pipeline.get_generation_config()
        generation_cfg.language = self._normalize_language(cfg.language)
        generation_cfg.max_new_tokens = cfg.max_new_tokens
        generation_cfg.temperature = cfg.temperature
        generation_cfg.return_timestamps = cfg.return_timestamps
        out = self.pipeline.generate(audio, generation_cfg)
        text = getattr(out, "text", None) or str(out)
        return WhisperResult(text=text.strip())

    @staticmethod
    def _normalize_language(language: str) -> str:
        if not language or language == "auto":
            return ""
        if language.startswith("<|") and language.endswith("|>"):
            return language
        return f"<|{language}|>"
