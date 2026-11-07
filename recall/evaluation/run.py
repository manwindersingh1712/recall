"""Eval runner: scores each retrieval mode on a labelled question set."""

import json
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import psycopg
from pydantic import BaseModel, Field, ValidationError, model_validator

from recall.evaluation.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from recall.ingest.embed import Embedder
from recall.models import Mode, SearchHit
from recall.retrieval.search import search

EVAL_USER_ID = UUID("00000000-0000-0000-0000-0000000000e1")

QuestionType = Literal["single_fact", "filter_semantic", "multi_hop"]
_TYPES: list[QuestionType] = ["single_fact", "filter_semantic", "multi_hop"]
_MODE_LABELS: dict[str, str] = {
    "vector": "Vector only",
    "keyword": "Keyword only",
    "hybrid": "Hybrid (RRF)",
}
NO_POLICY = "single_fact (excl. policy)"
_BLANK_ROWS = ["Hybrid + re-rank", "Hybrid + re-rank + graph", "Full (+ MMR, decay)"]


class Gold(BaseModel):
    """A fact and EVERY document that states it: a hit satisfies the item when its source_ref is
    any of `docs` and the chunk body contains `contains`."""

    docs: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)
    contains: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _legacy_doc(cls, data: Any) -> Any:
        if isinstance(data, dict) and "doc" in data:
            if "docs" in data:
                raise ValueError("gold has both 'doc' and 'docs'; use only 'docs'")
            data = {**data, "docs": [data["doc"]]}
            del data["doc"]
        return data


class Question(BaseModel):
    id: str
    type: QuestionType
    question: str
    gold: list[Gold] = Field(min_length=1)
    answer: str
    tags: list[str] = Field(default_factory=list)  # "policy": satisfied by company-wide docs


class ModeResult(BaseModel):
    mode: Mode
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    p95_ms: float
    cost_per_query_usd: float
    by_type: dict[str, dict[str, float]]


def load_questions(path: Path) -> list[Question]:
    questions = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            questions.append(Question.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as e:
            raise ValueError(f"{path}: line {n}: {e}") from e
    if not questions:
        raise ValueError(f"{path}: no questions")
    return questions


def _key(g: Gold) -> str:
    return f"{g.contains}::{'|'.join(sorted(g.docs))}"


def chunk_body(text: str, title: str | None) -> str:
    """Chunk text without the contextual "title — company" prefix paragraph."""
    if title and text.startswith(title) and "\n\n" in text:
        return text.split("\n\n", 1)[1]
    return text


def _body(h: SearchHit) -> str:
    return chunk_body(h.text, h.title)


def unreachable_gold(
    conn: psycopg.Connection, *, user_id: UUID, questions: list[Question]
) -> list[tuple[str, Gold, list[str]]]:
    """(question id, gold, offending docs) for every gold item where some listed doc has no live
    indexed chunk containing the phrase."""
    rows = conn.execute(
        "SELECT d.source_ref, d.title, c.text FROM chunks c "
        "JOIN documents d ON d.id = c.document_id "
        "WHERE c.user_id = %s AND c.superseded_by IS NULL",
        (user_id,),
    ).fetchall()
    bodies: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        bodies[r["source_ref"]].append(chunk_body(r["text"], r["title"]).lower())
    out = []
    for q in questions:
        for g in q.gold:
            needle = g.contains.lower()
            bad = [d for d in g.docs if not any(needle in b for b in bodies.get(d, []))]
            if bad:
                out.append((q.id, g, bad))
    return out


def label_hits(hits: list[SearchHit], gold: list[Gold]) -> list[set[str]]:
    """For each hit, the set of gold keys it satisfies (matched against the chunk body)."""
    labels = []
    for h in hits:
        body = _body(h).lower()
        labels.append(
            {_key(g) for g in gold if h.source_ref in g.docs and g.contains.lower() in body}
        )
    return labels


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def run_eval(
    conn: psycopg.Connection,
    *,
    user_id: UUID,
    embedder: Embedder,
    questions: list[Question],
    modes: list[Mode],
    k: int = 10,
) -> list[ModeResult]:
    if not questions:
        raise ValueError("run_eval needs at least one question")
    has_policy = any("policy" in q.tags for q in questions)
    results = []
    for mode in modes:
        scores: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        latencies: list[float] = []
        # untimed warm-up so connection/plan caches don't skew p95
        search(
            conn, user_id=user_id, query=questions[0].question, embedder=embedder, mode=mode, k=k
        )
        for q in questions:
            t0 = time.perf_counter()
            hits = search(
                conn, user_id=user_id, query=q.question, embedder=embedder, mode=mode, k=k
            )
            latencies.append((time.perf_counter() - t0) * 1000)
            retrieved = label_hits(hits, q.gold)
            relevant = {_key(g) for g in q.gold}
            row = (
                recall_at_k(retrieved, relevant, k),
                reciprocal_rank(retrieved, relevant),
                ndcg_at_k(retrieved, relevant, k),
            )
            scores["all"].append(row)
            scores[q.type].append(row)
            if has_policy and q.type == "single_fact" and "policy" not in q.tags:
                scores[NO_POLICY].append(row)
        by_type: dict[str, dict[str, float]] = {
            t: {
                "recall_at_10": _mean([r[0] for r in scores[t]]),
                "mrr": _mean([r[1] for r in scores[t]]),
                "n": float(len(scores[t])),
            }
            for t in [*_TYPES, NO_POLICY]
            if scores[t]
        }
        allrows = scores["all"]
        results.append(
            ModeResult(
                mode=mode,
                recall_at_10=_mean([r[0] for r in allrows]),
                mrr=_mean([r[1] for r in allrows]),
                ndcg_at_10=_mean([r[2] for r in allrows]),
                p95_ms=percentile(latencies, 95) if latencies else 0.0,
                cost_per_query_usd=0.0,
                by_type=by_type,
            )
        )
    return results


def render_results_md(
    results: list[ModeResult],
    *,
    corpus_docs: int,
    n_questions: int,
    embed_model: str,
    gold_reachable: tuple[int, int] | None = None,
    questions: list[Question] | None = None,
) -> str:
    by_mode = {r.mode: r for r in results}
    lines = [
        "# Recall eval results\n",
        (
            f"Date: {date.today().isoformat()} | Corpus: {corpus_docs} docs | "
            f"Questions: {n_questions} | Embedding model: {embed_model}"
            + (
                f" | Gold reachable: {gold_reachable[0]}/{gold_reachable[1]}"
                if gold_reachable
                else ""
            )
            + "\n"
        ),
        "| Configuration | Recall@10 | MRR@10 | p95 latency (ms) | Cost per query |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode, label in _MODE_LABELS.items():
        r = by_mode.get(mode)  # type: ignore[call-overload]
        if r is None:
            lines.append(f"| {label} |  |  |  |  |")
        else:
            lines.append(
                f"| {label} | {r.recall_at_10:.3f} | {r.mrr:.3f} | {r.p95_ms:.1f} | "
                f"${r.cost_per_query_usd:.4f} |"
            )
    for label in _BLANK_ROWS:
        lines.append(f"| {label} |  |  |  |  |")
    lines += [
        "",
        "## nDCG@10",
        "",
        "| Configuration | nDCG@10 |",
        "| --- | --- |",
    ]
    for r in results:
        lines.append(f"| {_MODE_LABELS[r.mode]} | {r.ndcg_at_10:.3f} |")
    lines += [
        "",
        "## By question type",
        "",
        "| Configuration | Type | n | Recall@10 | MRR@10 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in results:
        for t, m in r.by_type.items():
            lines.append(
                f"| {_MODE_LABELS[r.mode]} | {t} | {int(m['n'])} | "
                f"{m['recall_at_10']:.3f} | {m['mrr']:.3f} |"
            )
    if questions:
        lines += ["", *question_set_lines(questions)]
    return "\n".join(lines) + "\n"


def distinct_gold(questions: list[Question]) -> int:
    return len({(frozenset(g.docs), g.contains) for q in questions for g in q.gold})


def question_set_lines(questions: list[Question]) -> list[str]:
    lines = [
        "## Question set",
        "",
        "| Type | Questions | Distinct gold items |",
        "| --- | --- | --- |",
    ]
    for t in _TYPES:
        qs = [q for q in questions if q.type == t]
        if qs:
            lines.append(f"| {t} | {len(qs)} | {distinct_gold(qs)} |")
    policy = [g for q in questions if "policy" in q.tags for g in q.gold]
    if policy:
        sizes = [len(g.docs) for g in policy]
        lines += [
            "",
            (
                "Remote-policy items are satisfied by any chunk of any document of that company "
                f"stating the sentence ({min(sizes)}-{max(sizes)} documents); single_fact is also "
                "reported excluding policy questions."
            ),
        ]
    return lines


def write_results_md(
    results: list[ModeResult],
    path: Path,
    *,
    corpus_docs: int,
    n_questions: int,
    embed_model: str,
    gold_reachable: tuple[int, int] | None = None,
    questions: list[Question] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        render_results_md(
            results,
            corpus_docs=corpus_docs,
            n_questions=n_questions,
            embed_model=embed_model,
            gold_reachable=gold_reachable,
            questions=questions,
        )
    )
