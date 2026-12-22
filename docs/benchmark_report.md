# Benchmark Report

## Inference engine benchmark

**Status: Implemented (measured, 2026-12-12).** vLLM serving A/Bs on the ICRN H200 MIG 1g.18gb slice — offline block-FP8 weights/KV (vLLM's online FP8 was rejected by the quality gate for garbage output), AWQ, prefix caching, `max-num-seqs`, n-gram speculative decoding, Qwen3-8B-FP8 KV exhaustion, and a greedy-output quality guardrail — live in [inference_optimization_report.md](inference_optimization_report.md), with summaries under `artifacts/inference_bench/`. They measure the engine directly, not the FastAPI gateway; an end-to-end gateway run under the same load is still pending.

## v1 launch results (2026-12-22)

**Status: Implemented (measured on a laptop).** Artifacts: `artifacts/launch_v1/`. Interpretation and caveats:
[launch_v1_report.md](launch_v1_report.md).

| Test | Result |
|---|---|
| Retrieval Recall@3, original labels | semantic 16/22, keyword 16/22 |
| Retrieval Recall@3, extended labels (not blind) | semantic 22/22, keyword 20/22 |
| Unsupported-question safety | 4/4 in all four runs |
| Gateway, 50 concurrent streams, **fake** LLM | 0/300 failed; TTFT p50 301 ms, p99 730 ms (upstream itself takes 200 ms) |
| Gateway, 120 streams with a limit of 64, **fake** LLM | 36/360 rejected with 503; admitted requests p95 total 5.0 s |
| Kubernetes drills in `kind` | rolling update 0/1100, pod kill 0/500, database delete 43/600 |

The gateway rows say nothing about model performance. The table below used the older 367-course corpus.

## Retrieval evaluation results (July 2026 corpus)

**Status: Partial — local Docker/PostgreSQL baseline recorded; not an
ICRN/H200 benchmark.** The result measures retrieval evidence only, not answer
quality or relevance.

| Run | Corpus / embedding | Evidence Recall@3 | Non-filtered Recall@3 | Source correctness | Section correctness | Unsupported safety |
|---|---|---:|---:|---:|---:|---:|
| Semantic pgvector, listing-only baseline | 360 source-tagged courses; 268 MiniLM 384-d chunks | 14/30 (46.7%) | 8/22 (36.4%) | 9/30 (30.0%) | 6/16 (37.5%) | 1/4 (25.0%) |
| Semantic pgvector, enriched official catalog | 367 source-tagged courses; 1,045 MiniLM 384-d chunks | 17/30 (56.7%) | 9/22 (40.9%) | 13/30 (43.3%) | 7/16 (43.8%) | 1/4 (25.0%) |
| Keyword chunk baseline, enriched official catalog | Same enriched corpus / frozen cases | 17/30 (56.7%) | 9/22 (40.9%) | 15/30 (50.0%) | 4/16 (25.0%) | 0/4 (0.0%) |
| Semantic pgvector, production-router-aligned + scope guard | Same enriched corpus; 1,045 MiniLM 384-d chunks; 22 RAG evidence cases | 14/22 (63.6%) | 2/10 (20.0%) | 14/22 (63.6%) | 0/8 (0.0%) | 4/4 (100.0%) |
| Keyword chunk baseline, production-router-aligned + scope guard | Same corpus; 22 RAG evidence cases | 15/22 (68.2%) | 3/10 (30.0%) | 14/22 (63.6%) | 0/8 (0.0%) | 4/4 (100.0%) |
| Semantic pgvector, current corpus + curated career tags + scope guard | 367 source-tagged courses; 1,057 MiniLM 384-d chunks; 22 RAG evidence cases | 20/22 (90.9%) | 8/10 (80.0%) | 20/22 (90.9%) | 6/8 (75.0%) | 4/4 (100.0%) |
| Keyword chunk baseline, current corpus + curated career tags + scope guard | Same current corpus; 22 RAG evidence cases | 19/22 (86.4%) | 7/10 (70.0%) | 18/22 (81.8%) | 3/8 (37.5%) | 4/4 (100.0%) |

The raw local artifacts are intentionally uncommitted but available in the
working tree under `artifacts/retrieval_eval/20260713T084605Z-8b98e35/` and
`artifacts/retrieval_eval/20260713T084635Z-8b98e35/`. They use
`retrieval_cases.v1`, top-k 3, and
`sentence-transformers/all-MiniLM-L6-v2`. The enriched semantic and keyword
artifacts are `20260713T094627Z-973add9` and `20260713T094651Z-973add9`.
The production-router-aligned semantic and keyword artifacts before the scope
guard are `20260714T013614Z-9b2f556` and `20260714T013641Z-9b2f556`. The current
scope-guard runs are `20260714T020724Z-db49cad` and
`20260714T020752Z-db49cad`. The current tag-seeded runs are
`20260714T024007Z-d9c4569` (semantic) and `20260714T024037Z-d9c4569`
(keyword), with embedding-ingestion manifest
`backend/artifacts/embedding_ingestion/20260714T023923Z-d9c4569/manifest.json`.

The first three runs use the former policy, which treats all 30 evidence labels
as RAG cases and filters only eight ``metadata_filtered`` cases; their
non-filtered denominator is therefore 22. The production-router-aligned runs
derive eligibility and filters from the actual tool plan. They exclude the
eight prerequisite cases because chat uses the structured
``check_prerequisites`` tool for them, leaving 22 RAG evidence cases and four
safety cases. Their non-filtered denominator is the ten open-discovery cases,
so **40.9% and 20.0% are not directly comparable quality claims**. The current
tag-seeded run improves unfiltered semantic Recall@3 to 8/10 (80.0%) while
keeping all four unsupported cases safe. On the production RAG path, all 12
direct-ID lookup cases retrieved the requested course, and invented ``ECE 999``
returned no evidence. This is still retrieval evidence, not answer quality.

These results **forbid** a “92% answer relevance” claim. Official-description
enrichment reduced empty courses from 92/360 to 1/367, direct-ID routing made
exact course lookup behavior defensible, and the manually curated
`gpu_programming` tag recovered the GPU/CUDA paraphrase. The remaining quality
work is broader topic coverage and reranking calibration; semantic section
correctness is now 6/8 (75.0%) but is not a generation-quality score. The
scope guard rejects all four unsupported cases (4/4 safety) without weakening
the supported-query result.
