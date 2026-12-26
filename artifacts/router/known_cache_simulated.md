# Would it help the router to know the real cache contents? SIMULATED, 2026-12-25

`known` is the prefix policy with the true number of cached blocks of every replica at the moment of the request, instead of the router's own memory. It is the most that vLLM's KV cache events could give. Commands: `python -m scripts.router_sim ../artifacts/agent_serving/trace_shape.json --replicas 2,8 --rate-per-replica 0.2,0.25,0.3 --policies least_loaded,prefix,known --step-ms 20 --kv-tokens 32368 --repeats 6`, then with `--routers 2`, then with `--routers 2 --sticky`.

## One router pod

SIMULATED engines, real routing code. Mean ± 95% interval over 6 arrival sequences of 600 s (from repeat 0), 1 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0, max_seqs=256). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | least_loaded | 2760 | 8.7 ± 0.8 | 18.8 ± 2.5 | 87 ± 5 | 0 ± 0 | 71 ± 0 | 70 ± 0 | 1.01 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.2 | prefix | 2765 | 7.6 ± 0.6 | 16.8 ± 1.7 | 92 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.00 | -1.0 ± 0.4 | +4 ± 2 |
| 2 | 0.2 | known | 2767 | 7.7 ± 0.6 | 16.7 ± 1.6 | 92 ± 3 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | -1.0 ± 0.3 | +5 ± 3 |
| 2 | 0.25 | least_loaded | 3104 | 9.7 ± 0.6 | 20.7 ± 1.3 | 82 ± 4 | 0 ± 0 | 71 ± 0 | 70 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.25 | prefix | 3100 | 8.4 ± 0.4 | 17.6 ± 0.9 | 90 ± 2 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.01 | -1.3 ± 0.2 | +7 ± 2 |
| 2 | 0.25 | known | 3103 | 8.4 ± 0.3 | 17.9 ± 0.6 | 89 ± 2 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.00 | -1.3 ± 0.3 | +7 ± 3 |
| 2 | 0.3 | least_loaded | 3644 | 19.9 ± 9.4 | 51.4 ± 22.9 | 44 ± 21 | 0 ± 0 | 66 ± 4 | 67 ± 2 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.3 | prefix | 3702 | 14.4 ± 7.3 | 38.9 ± 20.7 | 63 ± 22 | 0 ± 0 | 71 ± 4 | 72 ± 2 | 1.01 ± 0.01 | -5.5 ± 3.9 | +19 ± 16 |
| 2 | 0.3 | known | 3703 | 15.1 ± 8.9 | 39.8 ± 23.7 | 63 ± 22 | 0 ± 0 | 70 ± 5 | 70 ± 3 | 1.01 ± 0.01 | -4.8 ± 3.8 | +19 ± 16 |
| 8 | 0.2 | least_loaded | 10353 | 8.9 ± 0.3 | 19.3 ± 0.7 | 87 ± 1 | 0 ± 0 | 65 ± 0 | 63 ± 0 | 1.02 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 10372 | 6.9 ± 0.2 | 14.4 ± 0.4 | 96 ± 0 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.00 | -2.0 ± 0.1 | +9 ± 1 |
| 8 | 0.2 | known | 10385 | 6.9 ± 0.1 | 14.4 ± 0.2 | 96 ± 0 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -2.0 ± 0.2 | +9 ± 1 |
| 8 | 0.25 | least_loaded | 12874 | 12.7 ± 0.9 | 27.6 ± 2.2 | 64 ± 6 | 0 ± 0 | 65 ± 0 | 63 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.25 | prefix | 12941 | 8.3 ± 0.3 | 17.4 ± 0.6 | 91 ± 1 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.00 | -4.5 ± 0.7 | +27 ± 5 |
| 8 | 0.25 | known | 12950 | 8.3 ± 0.3 | 17.4 ± 0.6 | 91 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -4.5 ± 0.7 | +27 ± 5 |
| 8 | 0.3 | least_loaded | 14189 | 36.5 ± 3.6 | 87.4 ± 6.2 | 14 ± 4 | 0 ± 0 | 60 ± 0 | 60 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 15761 | 10.7 ± 0.4 | 22.7 ± 0.9 | 77 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -25.8 ± 3.6 | +64 ± 7 |
| 8 | 0.3 | known | 15765 | 10.7 ± 0.4 | 22.7 ± 1.1 | 78 ± 3 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -25.8 ± 3.6 | +64 ± 6 |

## Two router pods, requests enter at random

SIMULATED engines, real routing code. Mean ± 95% interval over 6 arrival sequences of 600 s (from repeat 0), 2 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0, max_seqs=256). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.2 | least_loaded | 10326 | 10.0 ± 0.4 | 21.5 ± 0.7 | 81 ± 2 | 0 ± 0 | 62 ± 0 | 58 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 10361 | 8.6 ± 0.3 | 18.4 ± 0.5 | 89 ± 1 | 0 ± 0 | 67 ± 0 | 64 ± 0 | 1.02 ± 0.01 | -1.4 ± 0.2 | +7 ± 1 |
| 8 | 0.2 | known | 10368 | 7.4 ± 0.1 | 15.7 ± 0.3 | 94 ± 0 | 0 ± 0 | 72 ± 0 | 70 ± 0 | 1.02 ± 0.01 | -2.5 ± 0.3 | +12 ± 1 |
| 8 | 0.3 | least_loaded | 14056 | 43.1 ± 1.6 | 98.6 ± 5.7 | 8 ± 3 | 0 ± 0 | 58 ± 0 | 55 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 14314 | 31.8 ± 3.9 | 79.7 ± 6.8 | 18 ± 5 | 0 ± 0 | 61 ± 1 | 61 ± 0 | 1.03 ± 0.01 | -11.3 ± 2.8 | +10 ± 3 |
| 8 | 0.3 | known | 15662 | 12.8 ± 0.9 | 28.0 ± 3.5 | 64 ± 6 | 0 ± 0 | 72 ± 1 | 70 ± 1 | 1.02 ± 0.01 | -30.3 ± 1.4 | +56 ± 8 |

## Two router pods, a conversation always enters at the same one

SIMULATED engines, real routing code. Mean ± 95% interval over 6 arrival sequences of 600 s (from repeat 0), 2 router pod(s), sticky; Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0, max_seqs=256). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.2 | least_loaded | 10341 | 9.0 ± 0.3 | 19.2 ± 0.6 | 87 ± 1 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 10378 | 7.0 ± 0.1 | 14.5 ± 0.3 | 96 ± 0 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.00 | -2.0 ± 0.2 | +9 ± 1 |
| 8 | 0.2 | known | 10381 | 6.9 ± 0.2 | 14.5 ± 0.2 | 96 ± 0 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -2.0 ± 0.2 | +9 ± 1 |
| 8 | 0.3 | least_loaded | 14193 | 37.0 ± 2.8 | 87.5 ± 5.5 | 13 ± 4 | 0 ± 0 | 60 ± 0 | 60 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 15760 | 10.8 ± 0.4 | 23.3 ± 0.9 | 76 ± 2 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.02 | -26.1 ± 2.9 | +63 ± 6 |
| 8 | 0.3 | known | 15768 | 10.8 ± 0.3 | 23.0 ± 1.0 | 77 ± 2 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -26.1 ± 2.8 | +63 ± 6 |
