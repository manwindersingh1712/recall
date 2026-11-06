"""A no-API-key backend: drive the logged-in `claude` CLI behind the SDK surface the scripts use.

`CLIClient().messages.create(model=, max_tokens=, system=, messages=[...], **ignored)` runs
`claude -p` with tools disabled and returns an SDK-shaped message (`.content` text blocks,
`.stop_reason`). Extra kwargs (output_config, thinking, max_tokens) have no CLI equivalent
and are ignored.
"""

from __future__ import annotations

import os
import signal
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


def _run(argv: list[str], user: str, cwd: str) -> subprocess.CompletedProcess[str]:
    """Popen in its own session so a timeout can kill the whole process group."""
    with subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        start_new_session=True,
    ) as proc:
        try:
            out, err = proc.communicate(user, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            raise
        return subprocess.CompletedProcess(argv, proc.returncode, out, err)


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
            "--strict-mcp-config",  # no --mcp-config given, so no MCP servers
            "--disable-slash-commands",  # no skills
            "--setting-sources",
            "",  # no user/project/local settings, hooks or plugins
            "--system-prompt",
            system,
        ]
        last = "unknown failure"
        for _ in range(ATTEMPTS):
            # a scratch cwd keeps any project CLAUDE.md / repo context out of the prompt
            with tempfile.TemporaryDirectory(prefix="claude-cli-") as cwd:
                try:
                    proc = _run(argv, user, cwd)
                except FileNotFoundError as exc:
                    raise CLIError(f"claude CLI not found on PATH: {exc}") from exc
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
