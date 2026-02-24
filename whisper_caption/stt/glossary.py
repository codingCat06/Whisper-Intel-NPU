from __future__ import annotations

import json
from pathlib import Path


def load_glossary(glossary_path: str | None, default_glossary: dict[str, str]) -> dict[str, str]:
    if not glossary_path:
        return default_glossary
    path = Path(glossary_path)
    if not path.exists():
        return default_glossary
    with path.open("r", encoding="utf-8") as f:
        user_map = json.load(f)
    merged = dict(default_glossary)
    merged.update(user_map)
    return merged


def apply_glossary(text: str, mapping: dict[str, str]) -> str:
    output = text
    for src, dst in mapping.items():
        output = output.replace(src, dst)
    return output
