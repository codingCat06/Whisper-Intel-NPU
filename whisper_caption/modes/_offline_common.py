"""Shared utilities for offline (non-realtime) transcription modes."""

from __future__ import annotations

import shutil
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..stt.glossary import apply_glossary, load_glossary
from ..stt.merge import merge_text_chunks
from ..stt.whisper_ov import WhisperOV


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class TimedSegment:
    start: float
    end: float
    text: str


# ---------------------------------------------------------------------------
# Language helpers
# ---------------------------------------------------------------------------

def normalize_lang_code(language: str | None) -> str:
    if not language or language == "auto":
        return "auto"
    cleaned = language.strip()
    if cleaned.startswith("<|") and cleaned.endswith("|>"):
        cleaned = cleaned[2:-2]
    if "-" in cleaned:
        cleaned = cleaned.split("-", maxsplit=1)[0]
    return cleaned.lower()


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_chunks(texts: list[str], source_lang: str, target_lang: str) -> list[str]:
    try:
        from deep_translator import GoogleTranslator  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Translation requires 'deep-translator'. Install dependencies from requirements.txt and retry."
        ) from exc

    translator = GoogleTranslator(source=source_lang, target=target_lang)
    translated: list[str] = []
    for idx, text in enumerate(texts, start=1):
        if not text.strip():
            translated.append(text)
            continue

        last_error: Exception | None = None
        for _ in range(3):
            try:
                translated_text = translator.translate(text)
                translated.append((translated_text or "").strip())
                break
            except Exception as err:
                last_error = err
                time.sleep(0.6)
        else:
            raise RuntimeError(f"Translation failed at chunk {idx}: {last_error}")

    return translated


# ---------------------------------------------------------------------------
# SRT formatting
# ---------------------------------------------------------------------------

def format_srt_time(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000.0)))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    sec = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{ms:03d}"


def write_srt(segments: list[TimedSegment], path: Path) -> None:
    lines: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        start = format_srt_time(seg.start)
        end = format_srt_time(max(seg.end, seg.start + 0.08))
        lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(seg.text.strip())
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# FFmpeg / audio conversion
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def ffmpeg_cmd() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_wav16k_mono(src: Path, dst: Path) -> Path:
    if src.suffix.lower() == ".wav":
        return src

    ffmpeg = ffmpeg_cmd()
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to convert non-wav audio/video. "
            "Install ffmpeg or imageio-ffmpeg and retry, "
            f"or provide a wav source (current: {src.name})."
        )
    run_cmd([ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)])
    return dst


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        n_frames = wf.getnframes()
        audio_i16 = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)

    if channels > 1:
        audio_i16 = audio_i16.reshape(-1, channels).mean(axis=1)
    audio = (audio_i16.astype(np.float32) / 32768.0).reshape(-1)
    return audio, sr


# ---------------------------------------------------------------------------
# Core offline transcription pipeline
# ---------------------------------------------------------------------------

def run_offline_pipeline(
    config: AppConfig,
    audio_source: Path,
    out_dir: Path,
    *,
    lang: str = "auto",
    translate_to: str | None = None,
    glossary_path: str | None = None,
) -> None:
    """Transcribe an audio/video file and save transcript + SRT.

    This is the shared core used by both ``youtube-url`` and ``file``
    subcommands.

    Parameters
    ----------
    config:
        Application configuration (model path, device, decode settings …).
    audio_source:
        Path to the source media file (mp4, mp3, wav, webm, …).
    out_dir:
        Directory where output files (transcript.txt, transcript.srt, …)
        will be written.
    lang:
        Source language code (``"ko"``, ``"en"``, ``"auto"``).
    translate_to:
        If set, produce an additional translated transcript in this language.
    glossary_path:
        Optional path to a JSON glossary file.
    """

    config.decode.language = lang
    config.decode.return_timestamps = True
    stt = WhisperOV(str(config.model_path), config.device, str(config.cache_dir))

    out_dir.mkdir(parents=True, exist_ok=True)

    wav_path = to_wav16k_mono(audio_source, out_dir / "audio_16k.wav")
    audio, sr = read_wav_mono(wav_path)

    chunk_size = sr * 30

    glossary = load_glossary(glossary_path, config.glossary)
    texts: list[str] = []
    timed_segments: list[TimedSegment] = []
    chunk_starts = list(range(0, len(audio), chunk_size))

    for idx, start_sample in enumerate(chunk_starts, start=1):
        chunk = audio[start_sample : start_sample + chunk_size]
        if chunk.size == 0:
            continue
        result = stt.transcribe(chunk, config.decode)
        cleaned = apply_glossary(result.text, glossary)
        texts.append(cleaned)

        chunk_offset_sec = float(start_sample) / float(sr)
        if result.chunks:
            for item in result.chunks:
                segment_text = apply_glossary(item.text, glossary).strip()
                if not segment_text:
                    continue
                seg_start = max(0.0, chunk_offset_sec + float(item.start_ts))
                seg_end = max(seg_start + 0.08, chunk_offset_sec + float(item.end_ts))
                timed_segments.append(TimedSegment(start=seg_start, end=seg_end, text=segment_text))
        elif cleaned:
            chunk_dur_sec = float(chunk.size) / float(sr)
            timed_segments.append(
                TimedSegment(start=chunk_offset_sec, end=chunk_offset_sec + chunk_dur_sec, text=cleaned)
            )

        print(f"processed chunk {idx}/{len(chunk_starts)}")

    # -- save transcript text ------------------------------------------------
    merged = merge_text_chunks(texts)
    txt_path = out_dir / "transcript.txt"
    txt_path.write_text(merged + "\n", encoding="utf-8")
    print(f"Saved transcript: {txt_path}")

    # -- save SRT ------------------------------------------------------------
    if timed_segments:
        srt_path = out_dir / "transcript.srt"
        write_srt(timed_segments, srt_path)
        print(f"Saved subtitles: {srt_path}")

    # -- optional translation ------------------------------------------------
    if translate_to:
        src_lang = normalize_lang_code(lang)
        dst_lang = normalize_lang_code(translate_to)
        print(f"Translating transcript: {src_lang} -> {dst_lang}")
        translated_chunks = translate_chunks(texts, source_lang=src_lang, target_lang=dst_lang)
        translated_merged = merge_text_chunks(translated_chunks)
        translated_path = out_dir / f"transcript.{dst_lang}.txt"
        translated_path.write_text(translated_merged + "\n", encoding="utf-8")
        print(f"Saved translated transcript: {translated_path}")

        if timed_segments:
            translated_lines = translate_chunks(
                [segment.text for segment in timed_segments],
                source_lang=src_lang,
                target_lang=dst_lang,
            )
            translated_timed_segments = [
                TimedSegment(start=segment.start, end=segment.end, text=line)
                for segment, line in zip(timed_segments, translated_lines, strict=False)
            ]
            translated_srt_path = out_dir / f"transcript.{dst_lang}.srt"
            write_srt(translated_timed_segments, translated_srt_path)
            print(f"Saved translated subtitles: {translated_srt_path}")
