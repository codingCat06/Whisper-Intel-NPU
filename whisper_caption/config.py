from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class DecodeConfig:
    language: str = "ko"
    temperature: float = 0.0
    max_new_tokens: int = 128
    return_timestamps: bool = False


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    dtype: str = "float32"
    window_sec: float = 12.0
    hop_sec: float = 1.0
    agc_target_rms: float = 0.035
    agc_max_gain: float = 6.0
    silence_flush_sec: float = 1.2


@dataclass
class StabilizerConfig:
    history_size: int = 6
    min_agree: int = 3


@dataclass
class AppConfig:
    model_path: Path = Path("models/whisper-large-v3-turbo-fp16-ov")
    cache_dir: Path = Path("models/whisper-large-v3-turbo-fp16-ov/cache")
    device: str = "NPU"
    decode: DecodeConfig = field(default_factory=DecodeConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stabilizer: StabilizerConfig = field(default_factory=StabilizerConfig)
    glossary: Dict[str, str] = field(default_factory=lambda: {
        "오픈비노": "OpenVINO",
        "오픈 비노": "OpenVINO",
        "엔피유": "NPU",
        "지피유": "GPU",
        "시피유": "CPU",
        "파이썬": "Python",
        "깃허브": "GitHub",
        "에이아이": "AI",
        "엘엘엠": "LLM",
    })
