# The official vLLM router against this one, end to end (SIMULATED engines)

`vllm-router` 0.1.18.1 (github.com/vllm-project/router) and `backend/router`, both as real
processes over HTTP, four simulated engines, the published trace shape, the same arrivals.
GitHub Actions run 51701954810, 2026-12-24, one runner per router. Rates are for all four
replicas; three repeats of 300 s; ± is a 95% interval over the repeats.

- `vllm_router`: default settings. `cache_aware` balances only when two replicas are more than 64 requests apart.
- `vllm_router_tuned`: `--balance-abs-threshold 1 --balance-rel-threshold 1.1`. One guess, not a search.
- `prefix`, `least_loaded`: this router.

| router | sessions/s, total | turns within 15 s | against ours, points | turn p50 | prompt tokens by replica, all rates |
|---|---:|---:|---:|---:|---|
| least_loaded | 0.8 | 93% | -3 ± 7 | 7.6 s | [25, 25, 25, 25] |
| least_loaded | 1.04 | 79% | -12 ± 13 | 10.4 s | [25, 25, 25, 25] |
| prefix | 0.8 | 96% | – | 6.6 s | [25, 25, 25, 25] |
| prefix | 1.04 | 90% | – | 8.2 s | [25, 25, 25, 25] |
| vllm_router | 0.8 | 46% | -51 ± 5 | 11.1 s | [30, 30, 22, 18] |
| vllm_router | 1.04 | 36% | -54 ± 44 | 23.8 s | [30, 30, 22, 18] |
| vllm_router_tuned | 0.8 | 95% | -1 ± 2 | 6.8 s | [25, 25, 25, 25] |
| vllm_router_tuned | 1.04 | 86% | -4 ± 0 | 9.0 s | [25, 25, 25, 25] |

One engine hangs 40 s after the start; the client gives up after 30 s without a byte.

| router | turns in 180 s | failed | last failed turn began after |
|---|---:|---:|---:|
| least_loaded | 203 | 1 | 21 s |
| prefix | 203 | 1 | 15 s |
| vllm_router | 175 | 167 | 179 s |
| vllm_router_tuned | 197 | 16 | 158 s |

Default settings: 546 of the 2,911 measured turns failed. A client gives up after 30 s without a byte.
In the hang test /health keeps answering 200, no probe restarts the engine, and there is one run.
An earlier run is not used: its requests had no tool_call_id and the official router refused them.
