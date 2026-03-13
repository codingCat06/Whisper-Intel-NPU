"""Offline transcription from a local media file (mp4, mp3, wav, …)."""

from __future__ import annotations

from pathlib import Path

from ..config import AppConfig
from ._offline_common import run_offline_pipeline


_SUPPORTED_EXTENSIONS = {
    ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv",   # video
    ".mp3", ".m4a", ".aac", ".ogg", ".flac", ".wav",   # audio
    ".wma", ".opus",
}


def run_local_file(
    config: AppConfig,
    file_path: str,
    *,
    lang: str = "auto",
    translate_to: str | None = None,
    glossary_path: str | None = None,
    output_dir: str | None = None,
) -> None:
    """Transcribe a local audio/video file.

    Parameters
    ----------
    config:
        Application configuration.
    file_path:
        Path to the local media file.
    lang:
        Source language code.
    translate_to:
        Optional target language for translation.
    glossary_path:
        Optional JSON glossary file path.
    output_dir:
        Override output directory.  Defaults to ``outputs/<stem>/``.
    """

    src = Path(file_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    ext = src.suffix.lower()
    if ext not in _SUPPORTED_EXTENSIONS:
        print(
            f"Warning: '{ext}' is not in the known extension list "
            f"({', '.join(sorted(_SUPPORTED_EXTENSIONS))}). "
            "Will attempt conversion anyway (ffmpeg required)."
        )

    if output_dir:
        out_dir = Path(output_dir)
    else:
        out_dir = Path("outputs") / src.stem

    run_offline_pipeline(
        config,
        audio_source=src,
        out_dir=out_dir,
        lang=lang,
        translate_to=translate_to,
        glossary_path=glossary_path,
    )
