# Recall eval results

Date: 2026-11-08 | Corpus: 400 docs | Questions: 50 | Embedding model: BAAI/bge-small-en-v1.5 | Gold reachable: 91/91

| Configuration | Recall@10 | MRR@10 | p95 latency (ms) | Cost per query |
| --- | --- | --- | --- | --- |
| Vector only | 0.888 | 0.771 | 13.2 | $0.0000 |
| Keyword only | 0.745 | 0.630 | 17.9 | $0.0000 |
| Hybrid (RRF) | 0.943 | 0.822 | 28.3 | $0.0000 |
| Hybrid + re-rank |  |  |  |  |
| Hybrid + re-rank + graph |  |  |  |  |
| Full (+ MMR, decay) |  |  |  |  |

## nDCG@10

| Configuration | nDCG@10 |
| --- | --- |
| Vector only | 0.767 |
| Keyword only | 0.620 |
| Hybrid (RRF) | 0.816 |

## By question type

| Configuration | Type | n | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| Vector only | single_fact | 20 | 1.000 | 0.761 |
| Vector only | filter_semantic | 15 | 0.861 | 0.908 |
| Vector only | multi_hop | 15 | 0.767 | 0.647 |
| Vector only | single_fact (excl. policy) | 15 | 1.000 | 0.682 |
| Keyword only | single_fact | 20 | 0.700 | 0.493 |
| Keyword only | filter_semantic | 15 | 0.550 | 0.713 |
| Keyword only | multi_hop | 15 | 1.000 | 0.728 |
| Keyword only | single_fact (excl. policy) | 15 | 0.667 | 0.489 |
| Hybrid (RRF) | single_fact | 20 | 1.000 | 0.638 |
| Hybrid (RRF) | filter_semantic | 15 | 0.844 | 0.967 |
| Hybrid (RRF) | multi_hop | 15 | 0.967 | 0.922 |
| Hybrid (RRF) | single_fact (excl. policy) | 15 | 1.000 | 0.551 |

## Question set

| Type | Questions | Distinct gold items |
| --- | --- | --- |
| single_fact | 20 | 20 |
| filter_semantic | 15 | 37 |
| multi_hop | 15 | 21 |

Remote-policy items are satisfied by any chunk of any document of that company stating the sentence (3-22 documents); single_fact is also reported excluding policy questions.
