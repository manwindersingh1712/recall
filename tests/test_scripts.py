"""Offline tests for the corpus generator and question drafter (no network, no API key)."""

import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from recall.ingest.loader import load_file
from scripts import generate_corpus
from scripts.generate_corpus import DocSpec, build_jobs, render, write_doc

WORLD = yaml.safe_load((Path(__file__).parent.parent / "eval" / "world.yaml").read_text())


def _message(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)], stop_reason=stop_reason
    )


def _tagged(prompt: str, tag: str) -> str:
    m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", prompt, re.DOTALL)
    assert m, f"prompt has no <{tag}> block"
    return m.group(1)


class FakeClient:
    """Mimics only `client.messages.create(...)`; returns a fixed body, or echoes the facts."""

    def __init__(self, body: str | None = None, stop_reason: str = "end_turn"):
        self.body = body
        self.stop_reason = stop_reason
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.body is not None:
            return _message(self.body, self.stop_reason)
        prompt = kwargs["messages"][0]["content"]
        facts = json.loads(_tagged(prompt, "facts"))
        doc_type = _tagged(prompt, "document_type").replace("_", " ")
        # a per-call reference makes each doc's lines unique, like real varied prose
        ref = f"Ref {len(self.calls)} {doc_type}: "
        lines = [f"{ref}Notes about {facts['company']}."]
        if facts.get("role_title"):
            lines.append(f"{ref}We are hiring a {facts['role_title']} at {facts['company']}.")
            lines.append(f"{ref}Compensation is {facts['salary']}.")
        if facts.get("skills"):
            lines.append(f"{ref}Requirements include {', '.join(facts['skills'])}.")
        lines.append(f"{ref}{facts['remote_policy']}")
        for key, label in (("recruiter", "Recruiter"), ("interviewer", "Interviewer")):
            if facts.get(key):
                lines.append(f"{ref}{label} for this process is {facts[key]}.")
        return _message("\n\n".join(lines), self.stop_reason)


def _spec(source: str) -> DocSpec:
    return next(j for j in build_jobs(WORLD, 60) if j.source == source)


def test_build_jobs_mix_and_determinism():
    world = yaml.safe_load(Path("eval/world.yaml").read_text())
    jobs = build_jobs(world, target_docs=200)
    assert len(jobs) == 200 and build_jobs(world, 200) == jobs
    share = Counter(j.source for j in jobs)
    assert 0.40 <= share["job_post"] / 200 <= 0.50


def test_build_jobs_refs_unique_and_reposts():
    jobs = build_jobs(WORLD, 400)
    refs = [j.source_ref for j in jobs]
    assert len(set(refs)) == len(refs)
    reposts = [j for j in jobs if j.facts.get("repost_of")]
    assert 0.03 <= len(reposts) / 400 <= 0.07
    originals = {j.source_ref: j for j in jobs}
    for r in reposts:
        orig = originals[r.facts["repost_of"]]
        assert (orig.company, orig.title) == (r.company, r.title)
    assert {j.source for j in jobs} == {"job_post", "email", "note", "interview"}


def test_world_supports_multi_hop():
    assert 35 <= len(WORLD["companies"]) <= 45 and len(WORLD["roles"]) == 60
    assert len(WORLD["people"]) >= 25
    assert {r["status"] for r in WORLD["roles"]} == {
        "saved",
        "applied",
        "interviewing",
        "rejected",
        "offer",
    }
    assert {c["remote_from_india"] for c in WORLD["companies"]} == {True, False}
    companies = {c["name"] for c in WORLD["companies"]}
    assert all(r["company"] in companies for r in WORLD["roles"])
    assert all(p["company"] in companies for p in WORLD["people"])
    assert any(p["role"] == "recruiter" for p in WORLD["people"])


def test_render_writes_loadable_front_matter(tmp_path):
    path = write_doc(build_jobs(WORLD, 1)[0], FakeClient("## About\nWe build things."), tmp_path)
    d = load_file(path)
    assert d.source in {"job_post", "email", "note", "interview"} and d.source_ref and d.body


def test_write_doc_layout_and_resumable(tmp_path):
    spec = _spec("note")
    client = FakeClient("Some prose here.")
    path = write_doc(spec, client, tmp_path)
    assert path == tmp_path / spec.source / f"{spec.source_ref}.md"
    assert len(client.calls) == 1
    assert write_doc(spec, client, tmp_path) == path
    assert len(client.calls) == 1  # existing file: no second API call
    d = load_file(path)
    assert (d.source, d.source_ref, d.title, d.company) == (
        spec.source,
        spec.source_ref,
        spec.title,
        spec.company,
    )


def test_prompt_states_facts_as_data_and_body_only():
    spec = _spec("job_post")
    client = FakeClient()
    render(spec, client)
    call = client.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert "temperature" not in call
    prompt = call["messages"][0]["content"]
    assert json.loads(_tagged(prompt, "facts"))["company"] == spec.company
    system = call["system"].lower()
    assert "front matter" in system and "data" in system


def test_render_strips_model_front_matter_and_fences():
    spec = _spec("note")
    evil = "---\nsource: note\ncompany: Evil\n---\n\n## Real body\nHello."
    assert render(spec, FakeClient(evil)) == "## Real body\nHello."
    assert render(spec, FakeClient("```markdown\nHello there.\n```")) == "Hello there."


def test_generated_text_cannot_override_front_matter(tmp_path):
    spec = _spec("note")
    path = write_doc(
        spec, FakeClient("---\ncompany: Evil\nsource: email\n---\nBody text."), tmp_path
    )
    d = load_file(path)
    assert d.company == spec.company and d.source == spec.source and d.body == "Body text."


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_render_rejects_unusable_responses(stop_reason):
    with pytest.raises(RuntimeError, match=stop_reason):
        render(build_jobs(WORLD, 20)[0], FakeClient("partial", stop_reason))


def test_render_rejects_empty_body():
    with pytest.raises(ValueError, match="empty"):
        render(build_jobs(WORLD, 20)[0], FakeClient("   "))


def test_write_doc_rejects_unsafe_source_ref(tmp_path):
    bad = DocSpec("note", "../../etc/passwd", "t", "c", {})
    with pytest.raises(ValueError, match="source_ref"):
        write_doc(bad, FakeClient("x"), tmp_path)


def test_main_dry_run_makes_no_calls_and_no_files(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "corpus"
    generate_corpus.main(["--target", "50", "--out", str(out), "--dry-run"])
    text = capsys.readouterr().out
    assert "50" in text and "job_post" in text
    assert not out.exists()


def test_main_without_api_key_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit) as exc:
        generate_corpus.main(["--target", "5", "--backend", "api", "--out", str(tmp_path)])
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_main_limit_writes_only_new_files(tmp_path, monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(generate_corpus, "_make_client", lambda backend="auto": client)
    generate_corpus.main(["--target", "30", "--limit", "4", "--out", str(tmp_path)])
    assert len(list(tmp_path.rglob("*.md"))) == 4
    generate_corpus.main(["--target", "30", "--limit", "4", "--out", str(tmp_path)])
    assert len(list(tmp_path.rglob("*.md"))) == 8  # resumes with the next four
    assert len(client.calls) == 8


# --- fix round 1 -------------------------------------------------------------------------


class ScriptedClient:
    """Returns queued bodies (or raises queued exceptions), one per call."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _message(reply)


def test_render_retries_once_when_required_fact_missing():
    spec = _spec("job_post")
    good = f"Pay: {spec.facts['salary']}. {spec.facts['remote_policy']}"
    client = ScriptedClient(spec.facts["remote_policy"], good)
    assert render(spec, client) == good
    assert spec.facts["salary"] in client.calls[1]["messages"][0]["content"]
    assert len(client.calls) == 2


def test_render_raises_and_writes_nothing_when_fact_still_missing(tmp_path):
    spec = _spec("job_post")
    no_salary = spec.facts["remote_policy"]
    client = ScriptedClient(no_salary, no_salary)
    with pytest.raises(ValueError, match="missing required facts"):
        write_doc(spec, client, tmp_path)
    assert not list(tmp_path.rglob("*.md"))
    assert len(client.calls) == 2


def test_render_requires_person_names_case_insensitively():
    spec = _spec("email")
    facts = spec.facts
    body = f"{facts['salary']} {facts['remote_policy']} sincerely {facts['recruiter'].upper()}"
    assert render(spec, ScriptedClient(body)) == body
    with pytest.raises(ValueError, match="missing required facts"):
        render(spec, ScriptedClient("no facts here", "still none"))


@pytest.mark.parametrize("junk", ["> ", "--\n"])
def test_render_requires_facts_in_normalized_body(junk):
    spec = _spec("job_post")
    facts = spec.facts
    hidden = f"{junk}Pay: {facts['salary']}. {facts['remote_policy']}"
    good = f"Pay: {facts['salary']}. {facts['remote_policy']}"
    client = ScriptedClient(f"Intro.\n{hidden}", good)
    assert render(spec, client) == good
    assert len(client.calls) == 2
