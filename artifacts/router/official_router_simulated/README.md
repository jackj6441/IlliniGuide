# The official vLLM router against this one, end to end (SIMULATED engines)

`vllm-router` 0.1.18.1 (github.com/vllm-project/router) and `backend/router`, both as real
processes over HTTP, four simulated engines (32,368 KV tokens and at most 32 requests each),
the published trace shape. GitHub Actions, 2026-12-25: steady runs 51710618009 (code f4ca1fa; `git_sha` in
the files is GitHub's test merge of it), fault runs 51741661871 (`git_sha` in the files).

- `vllm_router`: default settings. `vllm_router_tuned`: `--balance-abs-threshold 1 --balance-rel-threshold 1.1`, one guess and not a search.
- `prefix`, `least_loaded`: this router. `prefix_again` is `prefix` a second time: what two equal routers differ by.
- Steady: five runs of 300 s per rate. In each run all routers get the same arrivals on the same machine, in rotated order. ± is a 95% interval over the five runs. Rates are for all four replicas.

| router | sessions/s, total | turns within 15 s, % | against prefix, points | failed turns | busiest replica, % of the prompt tokens |
|---|---:|---:|---:|---:|---:|
| prefix | 0.8 | 95 ± 2 | – | 0 of 2156 | 26 |
| prefix_again | 0.8 | 95 ± 2 | +0 ± 0 | 0 of 2160 | 26 |
| least_loaded | 0.8 | 91 ± 3 | -4 ± 1 | 0 of 2150 | 25 |
| vllm_router | 0.8 | 46 ± 7 | -49 ± 8 | 557 of 2219 | 39 |
| vllm_router_tuned | 0.8 | 93 ± 2 | -2 ± 1 | 0 of 2157 | 26 |
| prefix | 1.04 | 87 ± 5 | – | 0 of 2885 | 26 |
| prefix_again | 1.04 | 87 ± 5 | -0 ± 1 | 0 of 2886 | 26 |
| least_loaded | 1.04 | 71 ± 13 | -16 ± 7 | 0 of 2839 | 25 |
| vllm_router | 1.04 | 35 ± 18 | -52 ± 17 | 503 of 2745 | 39 |
| vllm_router_tuned | 1.04 | 80 ± 8 | -7 ± 3 | 0 of 2872 | 26 |

One of 4 engines breaks after 40 s, and nothing restarts it. A client gives up after 30 s without a byte. One number per run.

| fault | router | turns | failed | last failed turn began after, s | turns within 15 s, % |
|---|---|---:|---:|---:|---:|
| hang | prefix | 490 | 1, 1, 4 | 31, 33, 33 | 97, 98, 96 |
| hang | vllm_router_tuned | 483 | 14, 9, 19 | 155, 134, 160 | 90, 92, 88 |
| crash | prefix | 491 | 2, 2, 4 | 35, 34, 33 | 97, 98, 96 |
| crash | vllm_router_tuned | 490 | 2, 2, 3 | 36, 37, 34 | 97, 98, 95 |
| errors | prefix | 490 | 0, 0, 0 | –, –, – | 98, 99, 98 |
| errors | vllm_router_tuned | 490 | 12, 12, 5 | 57, 55, 39 | 92, 90, 95 |
| stream_errors | prefix | 491 | 4, 5, 3 | 40, 42, 40 | 96, 95, 97 |
| stream_errors | vllm_router_tuned | 504 | 101, 68, 103 | 160, 156, 157 | 46, 48, 44 |
| slow | prefix | 488 | 0, 0, 0 | –, –, – | 93, 92, 91 |
| slow | vllm_router_tuned | 482 | 0, 0, 0 | –, –, – | 93, 92, 91 |

This comparison changed the router twice. `prefix`, failed turns in three runs:

| version | `errors` | `stream_errors` |
|---|---|---|
| f4ca1fa: the broken engine is tried every 10 s with a user's request | 12, 11, 16 | 13, 11, 13 |
| 30bd86c: it must first answer a request of the router | 4, 3, 5 | 4, 3, 5 |
| now: a 500 is tried again on another engine | 0, 0, 0 | 4, 5, 3 |

Limits: the engines are simulated; this router's parameters were chosen on the same kind of traffic;
no liveness probe restarts the broken engine, as Kubernetes would. `slow` means five times the step time.

Reproduce the table: `cd backend && python -m scripts.router_compare table ../artifacts/router/official_router_simulated`.
An earlier comparison (three runs, each router on its own machine, wrong token length) is replaced by this one.
