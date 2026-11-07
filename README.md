# Recall

A memory engine for my job-finding agent: it turns messy inputs (job posts, recruiter emails, notes, interview feedback) into a store the agent can query for structured, connected context, built in Python on PostgreSQL.

## Quickstart

```
make up && make migrate && uv run recall ingest tests/fixtures/docs && uv run recall search "postgres remote"
make test
```

Note: (re)start the API after the first `make migrate`; the pgvector types are registered when a connection opens, so a server started before the extension exists will not see them.

## Eval results (Phase 1: retrieval only)

400 synthetic documents (job posts, recruiter emails, interview notes, personal notes) generated from `eval/world.yaml`; 50 questions (20 single-fact, 15 filter, 15 multi-hop); embeddings `BAAI/bge-small-en-v1.5`. Produced by `uv run recall eval`; full tables in [`eval/results.md`](eval/results.md).

| Configuration | Recall@10 | MRR@10 | p95 latency (ms) |
| --- | --- | --- | --- |
| Vector only | 0.888 | 0.771 | 13.2 |
| Keyword only (any-term) | 0.745 | 0.630 | 17.9 |
| Hybrid (RRF) | 0.943 | 0.822 | 28.3 |
| Hybrid + re-rank, + graph, + MMR/decay | Phase 2 / 3 | | |

What the numbers say, and what they do not:

- Hybrid beats vector-only overall (recall@10 0.943 vs 0.888), mostly on multi-hop questions (0.967 vs 0.767), where keyword search finds the exact names and numbers that embeddings blur.
- Hybrid is **not** uniformly better: on single-fact questions both reach recall 1.000, but hybrid ranks the first hit lower (MRR@10 0.638 vs 0.761). Reciprocal rank fusion trades a sharp vector top hit for broader coverage.
- A gold item counts as found when a retrieved chunk comes from any document that states the fact (a role has 2-4 sibling postings and several emails with the same salary, recruiter and interviewer), so scores measure "found a correct source", not "found one particular document". Remote-policy items are the loosest (any of 3-22 documents); `eval/results.md` also reports single-fact without them.
- The corpus is synthetic and the questions are templated from the same world data, so absolute numbers are optimistic compared with real, messy memory. Treat the comparison between configurations as the result, not the absolute values.
- Questions were checked by independent AI reviewers against the corpus (`eval/verification.md`), not by a human. Spot-check `eval/questions.jsonl` before quoting numbers elsewhere.
- Retrieval only: no answer-generation quality, and cost per query is $0 because embeddings run locally. p95 is over 50 single-pass queries on a laptop.
- Application status ("which roles did I get rejected from?") is structured data, not document text, so those questions are for the Phase 2 structured-query tool.

Reproduce: `make up && make migrate && uv run recall eval` (re-embeds the corpus; about 30 seconds on a laptop).
