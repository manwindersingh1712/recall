"""A no-API-key backend: drive the logged-in `claude` CLI behind the SDK surface the scripts use.

`CLIClient().messages.create(model=, max_tokens=, system=, messages=[...], **ignored)` runs
`claude -p` with tools disabled and returns an SDK-shaped message (`.content` text blocks,
`.stop_reason`). Extra kwargs (output_config, thinking, max_tokens) have no CLI equivalent
and are ignored.
"""

from __future__ import annotations

import subprocess
import tempfile
from types import SimpleNamespace
from typing import Any

TIMEOUT_S = 120
ATTEMPTS = 2  # one retry
_ALIASES = {"sonnet": "sonnet", "opus": "opus", "haiku": "haiku"}


class CLIError(Exception):
    """The claude CLI failed (non-zero exit, timeout, or empty output) after the retry."""


def _alias(model: str) -> str:
    """claude-sonnet-5-5 -> sonnet; unknown names are passed to the CLI unchanged."""
    for family, alias in _ALIASES.items():
        if family in model:
            return alias
    return model


class _Messages:
    def create(
        self,
        *,
        model: str,
        system: str,
        messages: list[dict[str, Any]],
        **_ignored: Any,
    ) -> Any:
        user = "".join(m["content"] for m in messages if m["role"] == "user")
        argv = [
            "claude",
            "-p",
            "--model",
            _alias(model),
            "--tools",
            "",
            "--no-session-persistence",
            "--system-prompt",
            system,
        ]
        last = "unknown failure"
        for _ in range(ATTEMPTS):
            # a scratch cwd keeps any project CLAUDE.md / repo context out of the prompt
            with tempfile.TemporaryDirectory(prefix="claude-cli-") as cwd:
                try:
                    proc = subprocess.run(
                        argv,
                        input=user,
                        capture_output=True,
                        text=True,
                        timeout=TIMEOUT_S,
                        cwd=cwd,
                        check=False,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    last = f"{type(exc).__name__}: {exc}"
                    continue
            text = (proc.stdout or "").strip()
            if proc.returncode != 0:
                last = f"exit {proc.returncode}: {(proc.stderr or '').strip()[:200]}"
            elif not text:
                last = "empty output"
            else:
                return SimpleNamespace(
                    content=[SimpleNamespace(type="text", text=text)],
                    stop_reason="end_turn",
                )
        raise CLIError(f"claude CLI failed: {last}")


class CLIClient:
    def __init__(self) -> None:
        self.messages = _Messages()
