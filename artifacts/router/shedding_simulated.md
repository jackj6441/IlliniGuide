# Overload protection with the deployed engine (SIMULATED)

Engine fitted to the H200 slice with n-gram speculation and `--max-num-seqs 32` (32,368 KV tokens, 20 ms a step). Clients here wait forever; the real app gives up after 30 s.

## One router, no limit

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 0), 1 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2 | prefix | 1101 | 11.5 ± 11.5 | 25.4 ± 25.6 | 78 ± 41 | 0 ± 0 | 73 ± 8 | 73 ± 3 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 1 | 0.3 | prefix | 1481 | 42.3 ± 33.5 | 92.3 ± 70.8 | 26 ± 41 | 0 ± 0 | 64 ± 7 | 69 ± 3 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 1 | 0.45 | prefix | 1741 | 141.2 ± 41.1 | 296.1 ± 52.6 | 2 ± 4 | 0 ± 0 | 60 ± 2 | 66 ± 1 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4229 | 6.9 ± 0.3 | 14.7 ± 0.5 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 6198 | 13.5 ± 10.1 | 32.6 ± 30.8 | 71 ± 30 | 0 ± 0 | 73 ± 6 | 73 ± 2 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.45 | prefix | 7106 | 141.5 ± 8.2 | 299.0 ± 12.1 | 0 ± 0 | 0 ± 0 | 60 ± 0 | 67 ± 0 | 1.02 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |

## One router, limit 10

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 0), 1 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2 | prefix | 1065 | 7.5 ± 1.0 | 16.1 ± 2.4 | 90 ± 8 | 4 ± 5 | 76 ± 0 | 74 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 1 | 0.3 | prefix | 1374 | 8.6 ± 0.6 | 19.1 ± 1.1 | 75 ± 6 | 15 ± 7 | 76 ± 0 | 74 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 1 | 0.45 | prefix | 1536 | 9.8 ± 0.4 | 20.5 ± 0.7 | 53 ± 4 | 36 ± 4 | 75 ± 0 | 74 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4229 | 6.9 ± 0.3 | 14.7 ± 0.5 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 5993 | 9.5 ± 0.6 | 19.8 ± 1.1 | 80 ± 6 | 6 ± 4 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.45 | prefix | 6600 | 10.6 ± 0.2 | 22.0 ± 0.4 | 51 ± 2 | 34 ± 2 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |

## Two routers, each conversation at a fixed one, limit 10 in each: in effect up to 20

To repeat this now: `--routers 2 --sticky --max-inflight 20`, because the pods share the limit since then.

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 0), 2 router pod(s), sticky; Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | prefix | 4231 | 7.0 ± 0.3 | 14.7 ± 0.4 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 6308 | 10.7 ± 1.7 | 23.0 ± 3.7 | 77 ± 10 | 0 ± 0 | 74 ± 0 | 73 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.45 | prefix | 5296 | 27.7 ± 0.4 | 56.5 ± 2.1 | 5 ± 0 | 47 ± 2 | 61 ± 1 | 70 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |

## Two routers, limit 5 in each: a limit of 10, shared

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 0), 2 router pod(s), sticky; Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | prefix | 4230 | 7.0 ± 0.3 | 14.8 ± 0.5 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 5863 | 9.3 ± 0.5 | 19.5 ± 0.8 | 79 ± 6 | 8 ± 4 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.45 | prefix | 6459 | 10.6 ± 0.2 | 22.0 ± 0.3 | 51 ± 3 | 36 ± 3 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
