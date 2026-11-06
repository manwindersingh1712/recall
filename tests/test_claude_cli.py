"""CLIClient and backend selection, offline: subprocess.run is always faked."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import draft_questions, generate_corpus
from scripts.claude_cli import CLIClient, CLIError

REPO = Path(__file__).resolve().parents[1]


class FakeRun:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def done(out="hello", code=0):
    return SimpleNamespace(returncode=code, stdout=out, stderr="boom")


def create(client):
    return client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=100,
        output_config={"effort": "low"},
        system="SYS",
        messages=[{"role": "user", "content": "USER"}],
    )


def test_success_returns_text_block(monkeypatch):
    run = FakeRun(done("  the body \n"))
    monkeypatch.setattr(subprocess, "run", run)
    resp = create(CLIClient())
    assert resp.stop_reason == "end_turn"
    assert [(b.type, b.text) for b in resp.content] == [("text", "the body")]
    argv, kw = run.calls[0]
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv and "--bare" not in argv
    assert argv[argv.index("--system-prompt") + 1] == "SYS"
    assert kw["input"] == "USER" and kw["timeout"] == 120
    assert not kw.get("shell")
    cwd = Path(kw["cwd"]).resolve()
    assert cwd != REPO and REPO not in cwd.parents


def test_nonzero_exit_retries_once_then_raises(monkeypatch):
    run = FakeRun(done(code=1), done(code=1))
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(CLIError):
        create(CLIClient())
    assert len(run.calls) == 2


def test_retry_can_recover(monkeypatch):
    run = FakeRun(subprocess.TimeoutExpired("claude", 120), done("ok"))
    monkeypatch.setattr(subprocess, "run", run)
    assert create(CLIClient()).content[0].text == "ok"


def test_timeout_twice_raises(monkeypatch):
    t = subprocess.TimeoutExpired("claude", 120)
    monkeypatch.setattr(subprocess, "run", FakeRun(t, t))
    with pytest.raises(CLIError):
        create(CLIClient())


def test_empty_stdout_raises(monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun(done("  \n"), done("")))
    with pytest.raises(CLIError):
        create(CLIClient())


def test_unknown_model_passes_through(monkeypatch):
    run = FakeRun(done())
    monkeypatch.setattr(subprocess, "run", run)
    CLIClient().messages.create(
        model="claude-opus-4-8",
        max_tokens=1,
        system="s",
        messages=[{"role": "user", "content": "u"}],
    )
    assert run.calls[0][0][run.calls[0][0].index("--model") + 1] == "opus"


@pytest.mark.parametrize("script", [generate_corpus, draft_questions])
def test_backend_auto_selection(script, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert isinstance(script._make_client("auto"), CLIClient)
    assert isinstance(script._make_client("cli"), CLIClient)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert type(script._make_client("auto")).__module__.startswith("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        script._make_client("api")


class OkClient:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.messages = self

    def create(self, **kw):
        prompt = kw["messages"][0]["content"]
        if self.fail_on and self.fail_on in prompt:
            raise CLIError("claude exploded")
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=_body(prompt))],
        )


def _body(prompt):
    # include every fact value so the required-fact check passes
    import json
    import re

    facts = json.loads(re.search(r"<facts>\n(.*?)\n</facts>", prompt, re.DOTALL).group(1))
    return "Body. " + " ".join(str(v) for v in facts.values())


WORLD = yaml.safe_load((REPO / "eval/world.yaml").read_text())


def test_workers_write_all_and_failure_does_not_abort(tmp_path, monkeypatch, capsys):
    jobs = generate_corpus.build_jobs(WORLD, 12)
    bad = jobs[3]
    marker = bad.facts.get("title") or bad.title
    client = OkClient(fail_on=None)
    orig = client.create

    def create_(**kw):
        if bad.source_ref in kw["messages"][0]["content"] or marker in kw["messages"][0]["content"]:
            raise CLIError("claude exploded")
        return orig(**kw)

    client.create = create_
    monkeypatch.setattr(generate_corpus, "_make_client", lambda backend="auto": client)
    with pytest.raises(SystemExit) as exc:
        generate_corpus.main(["--target", "12", "--workers", "4", "--out", str(tmp_path)])
    assert exc.value.code == 1
    written = len(list(tmp_path.rglob("*.md")))
    assert 0 < written < 12
    assert not list(tmp_path.rglob("*.tmp"))
    err = capsys.readouterr()
    assert "FAILED" in err.err and "done:" in err.out


def test_workers_all_succeed_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_corpus, "_make_client", lambda backend="auto": OkClient())
    generate_corpus.main(
        ["--target", "12", "--workers", "4", "--limit", "5", "--out", str(tmp_path)]
    )
    assert len(list(tmp_path.rglob("*.md"))) == 5
    generate_corpus.main(["--target", "12", "--workers", "4", "--out", str(tmp_path)])
    assert len(list(tmp_path.rglob("*.md"))) == 12
