from __future__ import annotations

import argparse
from pathlib import Path

from .config import AppConfig


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-path", default="models/whisper-large-v3-turbo-fp16-ov")
    parser.add_argument("--cache-dir", default="models/whisper-large-v3-turbo-fp16-ov/cache")
    parser.add_argument("--device", default="NPU", choices=["NPU", "CPU", "GPU"])
    parser.add_argument("--lang", default="ko", help="auto|ko|en|...")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=128)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="whisper_live.py")
    _add_common_args(parser)

    sub = parser.add_subparsers(dest="command", required=True)

    mic = sub.add_parser("live-mic")
    _add_common_args(mic)
    mic.add_argument("--mic-index", type=int, default=None)
    mic.add_argument("--list-devices", action="store_true")

    sysa = sub.add_parser("live-system")
    _add_common_args(sysa)
    sysa.add_argument("--device-index", type=int, default=None)
    sysa.add_argument("--list-devices", action="store_true")

    yt = sub.add_parser("youtube-url")
    _add_common_args(yt)
    yt.add_argument("url")
    yt.add_argument("--translate-to", default=None)
    yt.add_argument("--glossary", default=None)

    fi = sub.add_parser("file")
    _add_common_args(fi)
    fi.add_argument("path", help="local media file (mp4, mp3, wav, …)")
    fi.add_argument("--translate-to", default=None)
    fi.add_argument("--glossary", default=None)
    fi.add_argument("--output-dir", default=None, help="override output directory")

    return parser


def _resolve_arg(args: argparse.Namespace, key: str):
    value = getattr(args, key)
    return value if value is not None else None


def _build_config(args: argparse.Namespace) -> AppConfig:
    cfg = AppConfig()
    cfg.model_path = Path(_resolve_arg(args, "model_path") or cfg.model_path)
    cfg.cache_dir = Path(_resolve_arg(args, "cache_dir") or cfg.cache_dir)
    cfg.device = _resolve_arg(args, "device") or cfg.device
    cfg.decode.language = _resolve_arg(args, "lang") or cfg.decode.language
    temp = _resolve_arg(args, "temperature")
    tokens = _resolve_arg(args, "max_new_tokens")
    cfg.decode.temperature = temp if temp is not None else cfg.decode.temperature
    cfg.decode.max_new_tokens = tokens if tokens is not None else cfg.decode.max_new_tokens
    return cfg


def main() -> None:
    args = build_parser().parse_args()
    config = _build_config(args)

    if args.command == "live-mic":
        from .modes.live_mic import run_live_mic

        run_live_mic(config, mic_index=args.mic_index, list_devices=args.list_devices)
    elif args.command == "live-system":
        from .modes.live_system import run_live_system

        run_live_system(config, device_index=args.device_index, list_devices=args.list_devices)
    elif args.command == "youtube-url":
        from .modes.youtube_url import run_youtube_url

        run_youtube_url(config, args.url, lang=config.decode.language, translate_to=args.translate_to, glossary_path=args.glossary)
    elif args.command == "file":
        from .modes.local_file import run_local_file

        run_local_file(
            config,
            args.path,
            lang=config.decode.language,
            translate_to=args.translate_to,
            glossary_path=args.glossary,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
