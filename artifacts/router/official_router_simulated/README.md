# The official vLLM router against this one, end to end (SIMULATED engines)

`vllm-router` 0.1.18.1 (github.com/vllm-project/router) and `backend/router`, both as real
processes over HTTP, four simulated engines (32,368 KV tokens and at most 32 requests each),
the published trace shape. GitHub Actions run 51710618009, 2026-12-25, code f4ca1fa (`git_sha` in the files is GitHub's test merge of it).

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
| hang | prefix | 491 | 1, 2, 4 | 31, 34, 33 | 97, 98, 95 |
| hang | vllm_router_tuned | 481 | 14, 10, 15 | 149, 151, 152 | 91, 91, 90 |
| crash | prefix | 491 | 2, 2, 4 | 35, 34, 33 | 97, 98, 96 |
| crash | vllm_router_tuned | 491 | 2, 0, 2 | 35, –, 33 | 97, 99, 97 |
| errors | prefix | 491 | 12, 11, 16 | 147, 149, 150 | 92, 91, 90 |
| errors | vllm_router_tuned | 489 | 2, 18, 6 | 159, 132, 39 | 97, 85, 95 |
| stream_errors | prefix | 492 | 13, 11, 13 | 159, 141, 149 | 91, 91, 91 |
| stream_errors | vllm_router_tuned | 501 | 88, 66, 110 | 159, 158, 160 | 53, 50, 40 |
| slow | prefix | 485 | 0, 0, 0 | –, –, – | 91, 94, 92 |
| slow | vllm_router_tuned | 485 | 0, 0, 0 | –, –, – | 93, 91, 90 |

Limits: the engines are simulated; this router's parameters were chosen on the same kind of traffic;
no liveness probe restarts the broken engine, as Kubernetes would. `slow` means five times the step time.

Reproduce the table: `cd backend && python -m scripts.router_compare table ../artifacts/router/official_router_simulated`.
An earlier comparison (three runs, each router on its own machine, wrong token length) is replaced by this one.
