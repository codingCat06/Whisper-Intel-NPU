from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import AppConfig
from ._offline_common import run_cmd, run_offline_pipeline


def _yt_dlp_cmd() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def _download_audio(url: str, out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    output_tpl = str(out_dir / "%(id)s.%(ext)s")
    yt_dlp = _yt_dlp_cmd()
    run_cmd([*yt_dlp, "--no-playlist", "-f", "bestaudio", "-o", output_tpl, url])
    meta_json = subprocess.check_output([*yt_dlp, "--no-playlist", "--dump-single-json", url], text=True)
    video_id = json.loads(meta_json)["id"]

    candidates = sorted(out_dir.glob(f"{video_id}.*"))
    if not candidates:
        raise FileNotFoundError("Downloaded audio not found")
    return candidates[-1], video_id


def run_youtube_url(
    config: AppConfig,
    url: str,
    lang: str = "auto",
    translate_to: str | None = None,
    glossary_path: str | None = None,
) -> None:
    download_root = Path("outputs") / "downloads"
    src_audio, video_id = _download_audio(url, download_root)
    out_dir = Path("outputs") / video_id

    run_offline_pipeline(
        config,
        audio_source=src_audio,
        out_dir=out_dir,
        lang=lang,
        translate_to=translate_to,
        glossary_path=glossary_path,
    )
