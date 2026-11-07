"""Draft the eval questions (20 single_fact / 15 filter_semantic / 15 multi_hop).

Questions and answers come from eval/world.yaml. Each gold item is a GROUP: the fact string itself
(which the corpus generator forced into every relevant document) plus EVERY corpus document in
scope whose indexed text states it, so a retriever returning any correct sibling is not penalised.
No model is called. The output is a DRAFT: a human must check every question against the corpus
before it becomes eval/questions.jsonl.

    uv run python scripts/draft_questions.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import yaml

from recall.evaluation.run import Gold, Question, chunk_body, distinct_gold
from recall.ingest.chunk import chunk_document
from recall.ingest.loader import discover, load_file
from recall.ingest.normalize import normalize
from recall.models import RawDocument

QUOTAS = {"single_fact": 20, "filter_semantic": 15, "multi_hop": 15}
MAX_FILTER_GOLD = 5
MIN_SKILL = 3  # "go" matches "going": too short to be a meaningful substring phrase


@dataclass(frozen=True)
class Need:
    """A fact string and every document (source_refs, sorted) that states it."""

    docs: tuple[str, ...]
    contains: str


class _Corpus:
    def __init__(self, corpus_dir: Path, world: dict | None = None):
        self.docs = sorted((load_file(p, corpus_dir) for p in discover(corpus_dir)), key=_ref)
        self.role_company = {r["id"]: r["company"] for r in (world or {}).get("roles", [])}
        # What the index actually holds: normalized text, then chunk bodies without the prefix.
        self.chunk_bodies = {
            d.source_ref: [
                chunk_body(c.text, d.title).lower()
                for c in chunk_document(
                    normalize(d.body), source=d.source, title=d.title, company=d.company
                )
            ]
            for d in self.docs
        }

    def stating(
        self,
        fact: str,
        *,
        sources: Sequence[str] | None = None,
        role_id: str | None = None,
        company: str | None = None,
        person: str | None = None,
    ) -> tuple[str, ...]:
        """source_refs of EVERY doc in scope with an indexed chunk body containing fact (the
        eval's own rule: case-insensitive substring). Re-check any group by grepping the corpus."""
        needle = fact.lower()
        out = []
        for d in self.docs:
            meta = d.metadata
            if sources is not None and d.source not in sources:
                continue
            if role_id is not None and meta.get("role_id") != role_id:
                continue
            if person is not None and meta.get("person") != person:
                continue
            if company is not None and company not in (
                d.company,
                self.role_company.get(meta.get("role_id", "")),
            ):
                continue
            if any(needle in b for b in self.chunk_bodies[d.source_ref]):
                out.append(d.source_ref)
        return tuple(out)

    def persons(self, source: str, role_id: str) -> list[str]:
        """Distinct `person` values of a role's docs of one source, sorted."""
        return sorted(
            {
                d.metadata["person"]
                for d in self.docs
                if d.source == source
                and d.metadata.get("role_id") == role_id
                and d.metadata.get("person")
            }
        )


def _ref(d: RawDocument) -> str:
    return d.source_ref


class Candidate(NamedTuple):
    question: str
    answer: str
    needs: list[Need]
    spread: tuple[str, str] = ("", "")  # (company, role) used to spread the quota
    tags: tuple[str, ...] = ()


def _round_robin[T](groups: Sequence[Sequence[T]]) -> list[T]:
    out: list[T] = []
    for i in range(max(map(len, groups), default=0)):
        out.extend(g[i] for g in groups if i < len(g))
    return out


def _spread(cands: list[Candidate], shift: int = 0) -> list[Candidate]:
    """Round-robin across companies (starting `shift` companies in, so parallel pools do not all
    draw the same first companies), and within a company across roles."""
    companies: dict[str, dict[str, list[Candidate]]] = {}
    for cand in cands:
        companies.setdefault(cand.spread[0], {}).setdefault(cand.spread[1], []).append(cand)
    groups = [_round_robin(list(roles.values())) for roles in companies.values()]
    k = shift % len(groups) if groups else 0
    return _round_robin(groups[k:] + groups[:k])


def _unique_roles(world: dict) -> list[dict]:
    """Roles whose "title at company" names exactly one role (else the question is ambiguous)."""
    seen = Counter((r["company"], r["title"]) for r in world["roles"])
    return [r for r in world["roles"] if seen[(r["company"], r["title"])] == 1]


def _salary(c: _Corpus, r: dict) -> Need:
    return Need(c.stating(r["salary"], role_id=r["id"]), r["salary"])


def _company_policy(world: dict, c: _Corpus, company: str) -> Need:
    policy = next(x["remote_policy"] for x in world["companies"] if x["name"] == company)
    return Need(c.stating(policy, company=company), policy)


def _recruiter(c: _Corpus, name: str) -> Need:
    return Need(c.stating(name, sources=["email"], person=name), name)


def _interviewer(c: _Corpus, r: dict, name: str) -> Need:
    return Need(c.stating(name, sources=["interview"], role_id=r["id"]), name)


def _role_fact(c: _Corpus, r: dict, fact: str) -> Need:
    """Fact stated in ANY doc of the role (job post, email, interview, note)."""
    return Need(c.stating(fact, role_id=r["id"]), fact)


def _post_states(c: _Corpus, r: dict, fact: str) -> bool:
    return bool(c.stating(fact, sources=["job_post"], role_id=r["id"]))


def _single_fact(world: dict, c: _Corpus) -> list[Candidate]:
    sal, rec, iv, pol = [], [], [], []
    for r in _unique_roles(world):
        co = r["company"]
        where = f"the {r['title']} role at {co}"
        sp = (co, r["id"])
        sal.append(
            Candidate(f"What salary range is listed for {where}?", r["salary"], [_salary(c, r)], sp)
        )
        n = _company_policy(world, c, co)
        pol.append(
            Candidate(
                f"What does {co}'s hiring material say about remote work from India?",
                n.contains,
                [n],
                sp,
                ("policy",),
            )
        )
        if len(who := c.persons("email", r["id"])) == 1:
            rec.append(
                Candidate(
                    f"Which recruiter emailed me about {where}?",
                    who[0],
                    [_recruiter(c, who[0])],
                    sp,
                )
            )
        if len(who := c.persons("interview", r["id"])) == 1:
            iv.append(
                Candidate(
                    f"Who interviewed me for {where}?", who[0], [_interviewer(c, r, who[0])], sp
                )
            )
    # spread each fact kind over companies, then interleave the kinds
    return _round_robin([_spread(sal), _spread(rec, 3), _spread(iv, 6), _spread(pol, 9)])


def _ambiguous_skills(world: dict) -> set[str]:
    """Skills too short, or a substring of another skill (java in javascript): a bare-name match
    would be satisfied by text about something else."""
    skills = {s for r in world["roles"] for s in r["skills"]}
    return {s for s in skills if len(s) < MIN_SKILL or any(s != t and s in t for t in skills)}


def _filter_semantic(world: dict, c: _Corpus) -> list[Candidate]:
    companies = {x["name"]: x for x in world["companies"]}
    roles = _unique_roles(world)
    bad = _ambiguous_skills(world)
    skills = sorted({s for r in roles for s in r["skills"]} - bad)
    cands: list[Candidate] = []

    def add(label: str, pred: Callable[[dict], bool], facts: Callable[[dict], list[str]]) -> None:
        hits = [r for r in roles if pred(r)]
        if not 2 <= len(hits) <= MAX_FILTER_GOLD:
            return
        needs = [
            # remote policy is company-wide; skills are role-wide (any doc of the role)
            Need(c.stating(f, company=r["company"]), f) if f == policy(r) else _role_fact(c, r, f)
            for r in hits
            for f in facts(r)
        ]
        # a hit role whose post does not state a fact would make the gold set partial
        if any(not n.docs for n in needs):
            return
        # a non-hit role whose post states every fact would make the world.yaml answer wrong
        if any(
            all(_post_states(c, r, f) for f in facts(r)) for r in world["roles"] if r not in hits
        ):
            return
        answer = "; ".join(f"{r['title']} at {r['company']}" for r in hits)
        cands.append(Candidate(label, answer, needs, (hits[0]["company"], hits[0]["id"])))

    def policy(r: dict) -> str:
        return companies[r["company"]]["remote_policy"]

    def rfi(r: dict) -> bool:
        return companies[r["company"]]["remote_from_india"]

    # Application status lives only in world.yaml, never in a document, so retrieval cannot
    # filter on it; status questions belong to the Phase 2 structured-query tool.
    for skill in skills:
        add(
            f"Which roles require {skill}?",
            lambda r, s=skill: s in r["skills"],
            lambda r, s=skill: [s],
        )
        add(
            f"Which roles requiring {skill} are at companies that allow remote work from India?",
            lambda r, s=skill: s in r["skills"] and rfi(r),
            lambda r, s=skill: [s, policy(r)],
        )
    for i, first in enumerate(skills):
        for second in skills[i + 1 :]:
            add(
                f"Which roles require both {first} and {second}?",
                lambda r, a=first, b=second: a in r["skills"] and b in r["skills"],
                lambda r, a=first, b=second: [a, b],
            )
    return _spread(cands)


def _multi_hop(world: dict, c: _Corpus) -> list[Candidate]:
    p1: list[Candidate] = []
    p2: list[Candidate] = []
    p3: list[Candidate] = []
    for r in _unique_roles(world):
        co = r["company"]
        recruiters = [
            p["name"] for p in world["people"] if p["company"] == co and p["role"] == "recruiter"
        ]
        if not recruiters:
            continue
        rec = recruiters[0]
        if len(who := c.persons("interview", r["id"])) == 1:
            q = (
                f"Who is the recruiter at the company where {who[0]} interviewed me "
                f"for the {r['title']} role?"
            )
            p1.append(
                Candidate(q, rec, [_interviewer(c, r, who[0]), _recruiter(c, rec)], (co, r["id"]))
            )
        policy = _company_policy(world, c, co)
        yes = (
            "Yes"
            if next(x for x in world["companies"] if x["name"] == co)["remote_from_india"]
            else "No"
        )
        p2.append(
            Candidate(
                f"Does the company that recruiter {rec} works for allow remote work from India?",
                f"{yes}. {policy.contains}",
                [_recruiter(c, rec), policy],
                (co, r["id"]),
            )
        )
        q = (
            f"What salary range is listed for the {r['title']} role at the "
            f"company where recruiter {rec} works?"
        )
        p3.append(Candidate(q, r["salary"], [_recruiter(c, rec), _salary(c, r)], (co, r["id"])))
    return _round_robin([_spread(p1), _spread(p2), _spread(p3)])


def _gold_set(gold: list[Gold]) -> frozenset[tuple[frozenset[str], str]]:
    return frozenset((frozenset(g.docs), g.contains) for g in gold)


def _realise(
    cands: list[Candidate], qtype: str, prefix: str, allow_shortfall: bool = False
) -> list[Question]:
    quota = QUOTAS[qtype]
    out: list[Question] = []
    seen: set[str] = set()
    seen_gold: set[frozenset] = set()
    for cand in cands:
        if len(out) == quota:
            break
        if cand.question in seen or any(not n.docs for n in cand.needs):
            continue
        gold = list(
            {
                (n.contains, n.docs): Gold(docs=list(n.docs), contains=n.contains)
                for n in cand.needs
            }.values()
        )
        if _gold_set(gold) in seen_gold:  # same evidence as an earlier question
            continue
        seen.add(cand.question)
        seen_gold.add(_gold_set(gold))
        out.append(
            Question(
                id=f"{prefix}-{len(out) + 1:02d}",
                type=qtype,
                question=cand.question,
                gold=gold,
                answer=cand.answer,
                tags=list(cand.tags),
            )
        )
    if len(out) < quota and not allow_shortfall:
        raise ValueError(
            f"only {len(out)}/{quota} {qtype} questions from {len(cands)} candidates; "
            "the corpus is too small or too many facts are missing from it"
        )
    return out


def draft(world: dict, *, corpus_dir: Path, out: Path, allow_shortfall: bool = False) -> Path:
    corpus = _Corpus(corpus_dir, world)
    short: dict[str, int] = {}
    questions: list[Question] = []
    for qtype, prefix, build in (
        ("single_fact", "sf", _single_fact),
        ("filter_semantic", "fs", _filter_semantic),
        ("multi_hop", "mh", _multi_hop),
    ):
        got = _realise(build(world, corpus), qtype, prefix, allow_shortfall)
        short[qtype] = len(got)
        questions += got
        print(f"{qtype}: {len(got)} questions / {distinct_gold(got)} distinct gold items")
    if any(n < QUOTAS[t] for t, n in short.items()):
        for qtype, n in short.items():
            print(f"{qtype}: {n}/{QUOTAS[qtype]} drafted", file=sys.stderr)
        print(f"total: {len(questions)}/{sum(QUOTAS.values())} drafted", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(q.model_dump_json() + "\n" for q in questions), encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--world", type=Path, default=Path("eval/world.yaml"))
    ap.add_argument("--corpus", type=Path, default=Path("eval/corpus"))
    ap.add_argument("--out", type=Path, default=Path("eval/questions.draft.jsonl"))
    ap.add_argument(
        "--allow-shortfall",
        action="store_true",
        help="write the questions that were drafted when a type misses its quota (exit 0)",
    )
    args = ap.parse_args(argv)
    world = yaml.safe_load(args.world.read_text())
    path = draft(world, corpus_dir=args.corpus, out=args.out, allow_shortfall=args.allow_shortfall)
    counts = Counter(json.loads(line)["type"] for line in path.read_text().splitlines())
    print(f"wrote {path}: {dict(counts)} -- verify every question by hand before use")


if __name__ == "__main__":
    main()
