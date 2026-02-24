from __future__ import annotations

import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..stt.glossary import apply_glossary, load_glossary
from ..stt.merge import merge_text_chunks
from ..stt.whisper_ov import WhisperOV


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _yt_dlp_cmd() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def _ffmpeg_cmd() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _download_audio(url: str, out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output_tpl = str(out_dir / "%(id)s.%(ext)s")
    yt_dlp = _yt_dlp_cmd()
    _run([*yt_dlp, "--no-playlist", "-f", "bestaudio", "-o", output_tpl, url])
    meta_json = subprocess.check_output([*yt_dlp, "--no-playlist", "--dump-single-json", url], text=True)
    video_id = json.loads(meta_json)["id"]

    candidates = sorted(out_dir.glob(f"{video_id}.*"))
    if not candidates:
        raise FileNotFoundError("Downloaded audio not found")
    return candidates[-1], video_id


def _to_wav16k_mono(src: Path, dst: Path) -> Path:
    if src.suffix.lower() == ".wav":
        return src

    ffmpeg = _ffmpeg_cmd()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to convert non-wav audio. Install ffmpeg or imageio-ffmpeg and retry, "
            f"or provide a wav source (current: {src.name})."
        )
    _run([ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)])
    return dst


def _read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        n_frames = wf.getnframes()
        audio_i16 = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)

    if channels > 1:
        audio_i16 = audio_i16.reshape(-1, channels).mean(axis=1)
    audio = (audio_i16.astype(np.float32) / 32768.0).reshape(-1)
    return audio, sr


def run_youtube_url(
    config: AppConfig,
    url: str,
    lang: str = "auto",
    translate_to: str | None = None,
    glossary_path: str | None = None,
) -> None:
    if translate_to:
        print("[info] --translate-to is reserved for v2 pipeline; ignoring in v1.")

    config.decode.language = lang
    stt = WhisperOV(str(config.model_path), config.device, str(config.cache_dir))

    download_root = Path("outputs") / "downloads"
    src_audio, video_id = _download_audio(url, download_root)
    out_dir = Path("outputs") / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    wav_path = _to_wav16k_mono(src_audio, out_dir / "audio_16k.wav")
    audio, sr = _read_wav_mono(wav_path)

    chunk_size = sr * 30
    chunks = [audio[i : i + chunk_size] for i in range(0, len(audio), chunk_size)]

    glossary = load_glossary(glossary_path, config.glossary)
    texts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        if chunk.size == 0:
            continue
        result = stt.transcribe(chunk, config.decode)
        cleaned = apply_glossary(result.text, glossary)
        texts.append(cleaned)
        print(f"processed chunk {idx}/{len(chunks)}")

    merged = merge_text_chunks(texts)
    txt_path = out_dir / "transcript.txt"
    txt_path.write_text(merged + "\n", encoding="utf-8")
    print(f"Saved transcript: {txt_path}")
