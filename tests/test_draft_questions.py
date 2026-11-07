"""Offline tests for the gold-group question drafter (no model, no network)."""

import json
from pathlib import Path

import pytest
import yaml

from recall.evaluation.run import Gold, load_questions
from scripts import draft_questions
from scripts.draft_questions import QUOTAS, _Corpus, draft

WORLD = yaml.safe_load((Path(__file__).parent.parent / "eval" / "world.yaml").read_text())


def _doc(root: Path, source: str, ref: str, body: str, company: str = "Acme", **meta) -> None:
    front = yaml.safe_dump(
        {"source": source, "title": f"Title {ref}", "company": company, "source_ref": ref, **meta}
    )
    path = root / source / f"{ref}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{front}---\n\n{body}\n", encoding="utf-8")


def _tiny(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    _doc(root, "job_post", "jp-r1-0", "Pay is 30-40 LPA. Rust needed.", role_id="r1")
    _doc(root, "job_post", "jp-r1-1", "Compensation: 30-40 LPA.", role_id="r1")
    _doc(
        root,
        "email",
        "em-r1-0",
        "Salary 30-40 LPA. Regards, Pat Lee",
        role_id="r1",
        person="Pat Lee",
    )
    _doc(root, "email", "em-r1-1", "No pay info here. Pat Lee", role_id="r1", person="Pat Lee")
    _doc(root, "job_post", "jp-r2-0", "Pay is 30-40 LPA too.", role_id="r2")
    return root


def test_group_is_every_in_scope_doc_that_states_the_fact(tmp_path):
    c = _Corpus(_tiny(tmp_path))
    # all siblings of the role; the email lacking the salary is excluded; r2's same string too
    assert c.stating("30-40 LPA", role_id="r1") == ("em-r1-0", "jp-r1-0", "jp-r1-1")
    assert c.stating("30-40 LPA", role_id="r1", sources=["job_post"]) == ("jp-r1-0", "jp-r1-1")
    assert c.stating("pat lee", sources=["email"], person="Pat Lee") == ("em-r1-0", "em-r1-1")
    assert c.stating("nothing like this") == ()


def test_group_only_counts_text_the_index_holds(tmp_path):
    root = tmp_path / "corpus"
    _doc(root, "email", "em-a", "Hi.\n> Pay is 30-40 LPA", role_id="r1")
    assert _Corpus(root).stating("30-40 LPA") == ()  # quoted lines are dropped by normalize


def test_company_scope_uses_doc_company_or_role_company(tmp_path):
    root = tmp_path / "corpus"
    _doc(root, "job_post", "jp-1", "Acme is remote.", company="Acme", role_id="r1")
    _doc(root, "note", "nt-1", "Acme is remote.", company="Acme")
    _doc(root, "email", "em-1", "Acme is remote.", company="Other", role_id="r1")
    _doc(root, "job_post", "jp-2", "Acme is remote.", company="Other", role_id="r9")
    world = {"roles": [{"id": "r1", "company": "Acme"}]}
    c = _Corpus(root, world)
    assert c.stating("acme is remote", company="Acme") == ("em-1", "jp-1", "nt-1")


def test_gold_schema_loads_old_doc_and_new_docs(tmp_path):
    p = tmp_path / "q.jsonl"
    rows = [
        {"doc": "d1", "contains": "x"},
        {"docs": ["d1", "d2"], "contains": "y"},
    ]
    p.write_text(
        json.dumps({"id": "q", "type": "single_fact", "question": "?", "gold": rows, "answer": "a"})
        + "\n"
    )
    (q,) = load_questions(p)
    assert [g.docs for g in q.gold] == [["d1"], ["d1", "d2"]]


def _full_corpus(root: Path) -> Path:
    """Two job posts, three emails and two interview notes per role, all stating the facts."""
    companies = {c["name"]: c for c in WORLD["companies"]}
    recruiter = {p["company"]: p["name"] for p in WORLD["people"] if p["role"] == "recruiter"}
    for r in WORLD["roles"]:
        co, rid = r["company"], r["id"]
        policy = companies[co]["remote_policy"]
        skills = ", ".join(r["skills"])
        for n in range(2):
            _doc(
                root,
                "job_post",
                f"jp-{rid}-{n}",
                f"Pay {r['salary']}. Skills: {skills}.\n\n{policy}",
                co,
                role_id=rid,
            )
        for n in range(3):
            who = recruiter.get(co, "Zed Quill")
            _doc(
                root,
                "email",
                f"em-{rid}-{n}",
                f"Salary {r['salary']}. {policy} {who}",
                co,
                role_id=rid,
                person=who,
            )
        for n in range(2):
            _doc(
                root,
                "interview",
                f"iv-{rid}-{n}",
                f"Interviewer Ivy Hart. {r['salary']}",
                co,
                role_id=rid,
                person="Ivy Hart",
            )
    return root


@pytest.fixture(scope="module")
def full(tmp_path_factory) -> Path:
    return _full_corpus(tmp_path_factory.mktemp("full") / "corpus")


def test_draft_is_deterministic_and_makes_no_model_calls(full, tmp_path):
    a = draft(WORLD, corpus_dir=full, out=tmp_path / "a.jsonl", allow_shortfall=True)
    b = draft(WORLD, corpus_dir=full, out=tmp_path / "b.jsonl", allow_shortfall=True)
    assert a.read_text() == b.read_text() and a.read_text()
    # no model client, backend or phrase cache is left in the drafter
    assert not any(hasattr(draft_questions, n) for n in ("anthropic", "CLIClient", "PhraseCache"))


def test_drafted_groups_are_complete_and_scoped(full, tmp_path):
    out = draft(WORLD, corpus_dir=full, out=tmp_path / "q.jsonl", allow_shortfall=True)
    qs = load_questions(out)
    assert len({q.id for q in qs}) == len(qs) and len({q.question for q in qs}) == len(qs)
    by_id = {q.id: q for q in qs}
    sf01 = by_id["sf-01"]  # salary of r01: both posts, all three emails, both interviews
    (g,) = sf01.gold
    assert g.contains == "38-52 LPA"
    assert g.docs == sorted(
        [f"jp-r01-{n}" for n in range(2)]
        + [f"em-r01-{n}" for n in range(3)]
        + [f"iv-r01-{n}" for n in range(2)]
    )
    for q in qs:
        keys = [(x.contains, tuple(x.docs)) for x in q.gold]
        assert len(set(keys)) == len(keys)
        assert all(isinstance(x, Gold) and x.docs for x in q.gold)


def test_filter_skill_group_includes_every_role_doc_that_states_it(tmp_path):
    root = tmp_path / "corpus"
    _doc(root, "job_post", "jp-r1-0", "Needs rust daily.", role_id="r1")
    _doc(root, "job_post", "jp-r1-1", "A generic post.", role_id="r1")
    _doc(root, "email", "em-r1-0", "They asked about rust.", role_id="r1", person="Pat Lee")
    _doc(root, "email", "em-r1-1", "Nothing relevant.", role_id="r1", person="Pat Lee")
    _doc(root, "job_post", "jp-r2-0", "Needs rust too.", role_id="r2")
    _doc(root, "job_post", "jp-r3-0", "Needs rust as well.", role_id="r3")
    world = {
        "companies": [
            {"name": "Acme", "remote_policy": "Acme is remote.", "remote_from_india": False}
        ],
        "roles": [
            {"id": f"r{i}", "company": "Acme", "title": f"T{i}", "skills": ["rust"], "salary": "1"}
            for i in (1, 2, 3)
        ],
        "people": [],
    }
    c = _Corpus(root, world)
    cands = draft_questions._filter_semantic(world, c)
    (cand,) = [x for x in cands if x.question == "Which roles require rust?"]
    groups = {tuple(n.docs) for n in cand.needs}
    assert ("em-r1-0", "jp-r1-0") in groups  # role email included, doc without the skill not
    assert ("jp-r2-0",) in groups and ("jp-r3-0",) in groups


def test_policy_scope_is_company_wide(full, tmp_path):
    out = draft(WORLD, corpus_dir=full, out=tmp_path / "q.jsonl", allow_shortfall=True)
    for q in load_questions(out):
        if "policy" in q.tags:
            assert "job post" not in q.question.lower()
            assert any(d.startswith("em-") for g in q.gold for d in g.docs)
            assert any(d.startswith("jp-") for g in q.gold for d in g.docs)


def test_no_two_same_type_questions_share_a_gold_set(full, tmp_path):
    out = draft(WORLD, corpus_dir=full, out=tmp_path / "q.jsonl", allow_shortfall=True)
    seen = set()
    for q in load_questions(out):
        key = (q.type, draft_questions._gold_set(q.gold))
        assert key not in seen
        seen.add(key)


def test_single_fact_is_spread_across_companies(full, tmp_path):
    out = draft(WORLD, corpus_dir=full, out=tmp_path / "q.jsonl", allow_shortfall=True)
    sf = [q for q in load_questions(out) if q.type == "single_fact"]
    companies = {d.split("-")[1] for q in sf for g in q.gold for d in g.docs}
    assert len(companies) >= 8  # role ids stand in; far more than the first few roles


def test_round_robin_spread_across_companies_then_roles():
    mk = lambda co, role, n: draft_questions.Candidate(n, "", [], (co, role))
    cands = [mk("A", "a1", "1"), mk("A", "a1", "2"), mk("A", "a2", "3"), mk("B", "b1", "4")]
    assert [x.question for x in draft_questions._spread(cands)] == ["1", "4", "3", "2"]


def test_ambiguous_skills_are_skipped():
    world = {"roles": [{"skills": ["java", "javascript", "go", "rust"]}]}
    assert draft_questions._ambiguous_skills(world) == {"java", "go"}


def test_candidate_with_empty_group_is_dropped(tmp_path):
    world = {
        "companies": [{"name": "Acme", "remote_policy": "Nope.", "remote_from_india": True}],
        "roles": [
            {"id": "r1", "company": "Acme", "title": "Dev", "skills": [], "salary": "30-40 LPA"},
            {"id": "r3", "company": "Acme", "title": "Ops", "skills": [], "salary": "1-2 LPA"},
        ],
        "people": [],
    }
    c = _Corpus(_tiny(tmp_path), world)
    cands = draft_questions._single_fact(world, c)
    salary_q = {x.question: x.needs for x in cands if "salary" in x.question}
    assert salary_q["What salary range is listed for the Ops role at Acme?"][0].docs == ()
    got = draft_questions._realise(cands, "single_fact", "sf", allow_shortfall=True)
    texts = [q.question for q in got]
    assert "What salary range is listed for the Dev role at Acme?" in texts
    assert not any("Ops" in t for t in texts)


def test_shortfall_raises_without_flag(tmp_path):
    with pytest.raises(ValueError, match="questions from"):
        draft(WORLD, corpus_dir=_tiny(tmp_path), out=tmp_path / "q.jsonl")
    assert QUOTAS == {"single_fact": 20, "filter_semantic": 15, "multi_hop": 15}
