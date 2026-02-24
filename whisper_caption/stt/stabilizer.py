from __future__ import annotations

from collections import deque


def _normalize_for_compare(text: str) -> str:
    return " ".join((text or "").split())


def _lcp_tokens(token_lists: list[list[str]]) -> list[str]:
    if not token_lists:
        return []
    min_len = min(len(tokens) for tokens in token_lists)
    idx = 0
    while idx < min_len and all(tokens[idx] == token_lists[0][idx] for tokens in token_lists[1:]):
        idx += 1
    return token_lists[0][:idx]


class Stabilizer:
    """Prefix-agreement stabilizer for sliding-window hypotheses.

    - Keep last K hypotheses.
    - Commit stable prefix when last N hypotheses agree.
    - Keep remaining suffix as unstable.
    - On flush(), append unstable into stable and clear history.
    """

    def __init__(self, history_size: int = 6, min_agree: int = 3):
        self.history: deque[tuple[str, str]] = deque(maxlen=history_size)
        self.min_agree = min_agree
        self.stable_text = ""
        self.unstable_text = ""

    def update(self, hypothesis: str) -> tuple[str, str]:
        raw = (hypothesis or "").strip()
        norm = _normalize_for_compare(raw)
        if not norm:
            return self.stable_text, self.unstable_text

        self.history.append((norm, raw))
        current_norm_tokens = norm.split()

        stable_token_count = len(_normalize_for_compare(self.stable_text).split())
        if len(self.history) >= self.min_agree:
            recent = list(self.history)[-self.min_agree :]
            agreed_tokens = _lcp_tokens([n.split() for n, _r in recent])
            if len(agreed_tokens) > stable_token_count:
                self.stable_text = " ".join(agreed_tokens)
                stable_token_count = len(agreed_tokens)

        self.unstable_text = " ".join(current_norm_tokens[stable_token_count:]).strip()
        return self.stable_text, self.unstable_text

    def flush(self) -> tuple[str, str]:
        if self.unstable_text:
            self.stable_text = f"{self.stable_text} {self.unstable_text}".strip()
        self.unstable_text = ""
        self.history.clear()
        return self.stable_text, self.unstable_text
