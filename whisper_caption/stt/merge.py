from __future__ import annotations


def merge_text_chunks(chunks: list[str]) -> str:
    merged: list[str] = []
    for chunk in chunks:
        chunk = " ".join(chunk.split())
        if not chunk:
            continue
        if not merged:
            merged.append(chunk)
            continue
        prev_words = merged[-1].split()
        cur_words = chunk.split()
        overlap = 0
        max_k = min(12, len(prev_words), len(cur_words))
        for k in range(1, max_k + 1):
            if prev_words[-k:] == cur_words[:k]:
                overlap = k
        merged.append(" ".join(cur_words[overlap:]))
    return " ".join(p for p in merged if p).strip()
