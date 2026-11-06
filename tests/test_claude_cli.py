"""CLIClient and backend selection, offline: subprocess.run is always faked."""

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml

from scripts import draft_questions, generate_corpus
from scripts.claude_cli import CLIClient, CLIError

REPO = Path(__file__).resolve().parents[1]


class FakePopen:
    """Stands in for subprocess.Popen; results are queued per call."""

    calls: ClassVar[list] = []
    results: ClassVar[list] = []
    killed: ClassVar[list] = []

    def __init__(self, argv, **kw):
        FakePopen.calls.append((argv, kw))
        self.pid = 4242
        self.r = FakePopen.results.pop(0)
        self.returncode = getattr(self.r, "returncode", None)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def communicate(self, inp=None, timeout=None):
        self.inp, self.timeout = inp, timeout
        FakePopen.calls[-1][1]["_input"] = inp
        FakePopen.calls[-1][1]["_timeout"] = timeout
        if isinstance(self.r, BaseException):
            if timeout is None:
                return "", ""
            raise self.r
        return self.r.stdout, self.r.stderr


def fake_popen(monkeypatch, *results):
    FakePopen.calls, FakePopen.results, FakePopen.killed = [], list(results), []
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        "scripts.claude_cli.os.killpg", lambda pid, sig: FakePopen.killed.append(pid)
    )
    return FakePopen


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
    run = fake_popen(monkeypatch, done("  the body \n"))
    resp = create(CLIClient())
    assert resp.stop_reason == "end_turn"
    assert [(b.type, b.text) for b in resp.content] == [("text", "the body")]
    argv, kw = run.calls[0]
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--no-session-persistence" in argv and "--bare" not in argv
    assert argv[argv.index("--system-prompt") + 1] == "SYS"
    for flag in ("--strict-mcp-config", "--disable-slash-commands"):
        assert flag in argv
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert kw["_input"] == "USER" and kw["_timeout"] == 120
    assert not kw.get("shell") and kw["start_new_session"] is True
    cwd = Path(kw["cwd"]).resolve()
    assert cwd != REPO and REPO not in cwd.parents


def test_nonzero_exit_retries_once_then_raises(monkeypatch):
    run = fake_popen(monkeypatch, done(code=1), done(code=1))
    with pytest.raises(CLIError):
        create(CLIClient())
    assert len(run.calls) == 2


def test_retry_can_recover(monkeypatch):
    run = fake_popen(monkeypatch, subprocess.TimeoutExpired("claude", 120), done("ok"))
    assert create(CLIClient()).content[0].text == "ok"
    assert run.killed == [4242]  # the timed-out process group was killed


def test_timeout_twice_raises(monkeypatch):
    t = subprocess.TimeoutExpired("claude", 120)
    fake_popen(monkeypatch, t, t)
    with pytest.raises(CLIError):
        create(CLIClient())


def test_empty_stdout_raises(monkeypatch):
    fake_popen(monkeypatch, done("  \n"), done(""))
    with pytest.raises(CLIError):
        create(CLIClient())


def test_unknown_model_passes_through(monkeypatch):
    run = fake_popen(monkeypatch, done())
    CLIClient().messages.create(
        model="claude-opus-4-8",
        max_tokens=1,
        system="s",
        messages=[{"role": "user", "content": "u"}],
    )
    assert run.calls[0][0][run.calls[0][0].index("--model") + 1] == "opus"


def test_missing_binary_fails_fast_without_retry(monkeypatch):
    run = fake_popen(monkeypatch, FileNotFoundError("claude"))
    # FileNotFoundError is raised at spawn time, not from communicate
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("claude"))
    )
    with pytest.raises(CLIError, match="not found"):
        create(CLIClient())
    assert run.calls == []


def test_ask_skips_candidate_on_cli_error():
    class Boom:
        messages = None

        def __init__(self):
            self.messages = self

        def create(self, **kw):
            raise CLIError("down")

    need = draft_questions.Need(SimpleNamespace(body="doc body"), "must")
    assert draft_questions._ask(Boom(), need, None) is None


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
    facts = json.loads(re.search(r"<facts>\n(.*?)\n</facts>", prompt, re.DOTALL).group(1))
    return "Body. " + " ".join(str(v) for v in facts.values())


WORLD = yaml.safe_load((REPO / "eval/world.yaml").read_text())


def test_workers_write_all_and_failure_does_not_abort(tmp_path, monkeypatch, capsys):
    jobs = generate_corpus.build_jobs(WORLD, 12)
    bad = jobs[3]
    client = OkClient()
    orig = client.create

    def create_(**kw):
        prompt = kw["messages"][0]["content"]
        if (
            json.loads(re.search(r"<facts>\n(.*?)\n</facts>", prompt, re.DOTALL).group(1))
            == bad.facts
        ):
            raise CLIError("claude exploded")
        return orig(**kw)

    client.create = create_
    monkeypatch.setattr(generate_corpus, "_make_client", lambda backend="auto": client)
    with pytest.raises(SystemExit) as exc:
        generate_corpus.main(["--target", "12", "--workers", "4", "--out", str(tmp_path)])
    assert exc.value.code == 1
    assert len(list(tmp_path.rglob("*.md"))) == 11
    assert not list(tmp_path.rglob("*.tmp"))
    err = capsys.readouterr()
    assert err.err.count("FAILED") == 1 and "11 written, 1 failed" in err.out


def test_workers_all_succeed_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_corpus, "_make_client", lambda backend="auto": OkClient())
    generate_corpus.main(
        ["--target", "12", "--workers", "4", "--limit", "5", "--out", str(tmp_path)]
    )
    assert len(list(tmp_path.rglob("*.md"))) == 5
    generate_corpus.main(["--target", "12", "--workers", "4", "--out", str(tmp_path)])
    assert len(list(tmp_path.rglob("*.md"))) == 12
