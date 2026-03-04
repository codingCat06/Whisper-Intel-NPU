from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import openvino_genai

from ..config import DecodeConfig
@dataclass
class WhisperChunk:
    start_ts: float
    end_ts: float
    text: str


@dataclass
class WhisperResult:
    text: str
    chunks: list[WhisperChunk] = field(default_factory=list)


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

        text_value = getattr(out, "text", None)
        texts_value = getattr(out, "texts", None)
        if isinstance(text_value, str) and text_value.strip():
            text = text_value.strip()
        elif texts_value:
            text = " ".join(str(t).strip() for t in texts_value if str(t).strip()).strip()
        else:
            text = str(out).strip()

        parsed_chunks: list[WhisperChunk] = []
        raw_chunks = getattr(out, "chunks", None) or []
        for raw_chunk in raw_chunks:
            chunk_text = str(getattr(raw_chunk, "text", "") or "").strip()
            if not chunk_text:
                continue
            start_ts = float(getattr(raw_chunk, "start_ts", 0.0) or 0.0)
            end_ts = float(getattr(raw_chunk, "end_ts", start_ts) or start_ts)
            parsed_chunks.append(WhisperChunk(start_ts=start_ts, end_ts=end_ts, text=chunk_text))

        if not text and parsed_chunks:
            text = " ".join(chunk.text for chunk in parsed_chunks).strip()

        return WhisperResult(text=text, chunks=parsed_chunks)

    @staticmethod
    def _normalize_language(language: str) -> str:
        if not language or language == "auto":
            return ""
        if language.startswith("<|") and language.endswith("|>"):
            return language
        return f"<|{language}|>"
