from __future__ import annotations

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.text import Text


class CaptionLiveView:
    def __init__(self):
        self._live = Live(refresh_per_second=10)

    def __enter__(self):
        self._live.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._live.__exit__(exc_type, exc, tb)

    def update(self, mode: str, stable: str, unstable: str):
        stable_text = Text(stable or "", style="bold white")
        unstable_text = Text(unstable or "", style="yellow")
        content = Group(
            Text(f"Mode: {mode}", style="cyan"),
            Panel(stable_text, title="Stable"),
            Panel(unstable_text, title="Unstable"),
        )
        self._live.update(content)
