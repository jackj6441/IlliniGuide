# Routing policies on simulated engines

## Reported (repeats 200-204)

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=2600.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | round_robin | 2157 | 13.5 ± 2.5 | 30.7 ± 8.5 | 61 ± 12 | 67 ± 1 | 66 ± 1 | 1.02 ± 0.01 | +2.0 ± 1.8 | -10 ± 7 |
| 2 | 0.2 | least_loaded | 2161 | 11.4 ± 0.8 | 25.1 ± 2.8 | 71 ± 6 | 71 ± 0 | 70 ± 0 | 1.00 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.2 | prefix | 2165 | 10.4 ± 0.8 | 22.5 ± 1.9 | 78 ± 4 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.00 | -1.0 ± 0.1 | +7 ± 3 |
| 2 | 0.3 | round_robin | 2834 | 50.8 ± 14.2 | 110.4 ± 21.5 | 8 ± 2 | 60 ± 1 | 56 ± 1 | 1.01 ± 0.01 | +3.7 ± 7.1 | -1 ± 4 |
| 2 | 0.3 | least_loaded | 2852 | 47.1 ± 16.7 | 98.1 ± 22.4 | 8 ± 5 | 61 ± 1 | 58 ± 2 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.3 | prefix | 2924 | 34.7 ± 23.8 | 79.7 ± 34.9 | 20 ± 16 | 65 ± 3 | 63 ± 4 | 1.01 ± 0.01 | -12.5 ± 9.8 | +12 ± 13 |
| 4 | 0.2 | round_robin | 4400 | 15.9 ± 2.8 | 36.8 ± 6.7 | 47 ± 14 | 62 ± 1 | 60 ± 1 | 1.05 ± 0.04 | +3.2 ± 1.8 | -18 ± 8 |
| 4 | 0.2 | least_loaded | 4445 | 12.7 ± 1.1 | 27.5 ± 2.0 | 64 ± 6 | 68 ± 0 | 66 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4464 | 10.4 ± 0.6 | 22.0 ± 1.4 | 79 ± 3 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.02 | -2.2 ± 0.5 | +15 ± 3 |
| 4 | 0.3 | round_robin | 5658 | 62.1 ± 12.6 | 124.4 ± 22.1 | 3 ± 2 | 59 ± 0 | 53 ± 0 | 1.03 ± 0.01 | +7.3 ± 3.1 | -4 ± 5 |
| 4 | 0.3 | least_loaded | 5741 | 54.8 ± 15.3 | 109.2 ± 25.3 | 6 ± 6 | 60 ± 1 | 56 ± 2 | 1.02 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 5895 | 42.9 ± 21.2 | 88.7 ± 40.5 | 20 ± 24 | 65 ± 6 | 62 ± 8 | 1.02 ± 0.01 | -11.9 ± 6.7 | +14 ± 18 |
| 8 | 0.2 | round_robin | 8513 | 16.7 ± 1.8 | 38.4 ± 3.6 | 42 ± 8 | 59 ± 0 | 57 ± 1 | 1.05 ± 0.03 | +3.5 ± 0.9 | -19 ± 3 |
| 8 | 0.2 | least_loaded | 8546 | 13.1 ± 0.9 | 28.3 ± 2.3 | 62 ± 6 | 65 ± 0 | 63 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 8571 | 10.0 ± 0.4 | 21.0 ± 0.9 | 82 ± 2 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.1 ± 0.5 | +20 ± 4 |
| 8 | 0.3 | round_robin | 11248 | 59.5 ± 4.3 | 121.7 ± 11.5 | 2 ± 1 | 58 ± 0 | 52 ± 0 | 1.04 ± 0.03 | +4.2 ± 2.2 | -2 ± 1 |
| 8 | 0.3 | least_loaded | 11335 | 55.3 ± 5.7 | 109.0 ± 10.3 | 4 ± 2 | 59 ± 0 | 54 ± 1 | 1.03 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 11893 | 30.5 ± 11.4 | 74.5 ± 24.0 | 24 ± 11 | 65 ± 2 | 64 ± 4 | 1.03 ± 0.01 | -24.7 ± 8.3 | +20 ± 10 |

## Other prefill speeds, 4 replicas

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=1300.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 3687 | 68.6 ± 27.6 | 149.2 ± 47.0 | 4 ± 4 | 61 ± 2 | 58 ± 3 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 3910 | 44.3 ± 27.9 | 112.0 ± 55.6 | 15 ± 13 | 67 ± 4 | 65 ± 6 | 1.02 ± 0.01 | -24.3 ± 12.3 | +11 ± 9 |

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=5200.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 4469 | 8.4 ± 0.3 | 17.7 ± 0.5 | 89 ± 1 | 67 ± 0 | 66 ± 0 | 1.01 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4476 | 7.7 ± 0.2 | 16.1 ± 0.4 | 92 ± 1 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.01 | -0.7 ± 0.2 | +3 ± 0 |

## Tuning of the load factor (repeats 100-104, not used above)

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 100); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=2600.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | least_loaded | 2331 | 12.2 ± 1.4 | 27.2 ± 5.0 | 67 ± 10 | 71 ± 1 | 70 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.2 | prefix:1.05 | 2323 | 10.9 ± 0.7 | 23.8 ± 2.4 | 75 ± 5 | 75 ± 0 | 74 ± 0 | 1.00 ± 0.01 | -1.4 ± 0.7 | +9 ± 5 |
| 2 | 0.2 | prefix:1.25 | 2326 | 10.7 ± 0.6 | 23.0 ± 1.8 | 76 ± 5 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.01 | -1.5 ± 0.8 | +10 ± 5 |
| 2 | 0.2 | prefix:2 | 1702 | 136.3 ± 27.4 | 216.1 ± 28.3 | 0 ± 0 | 60 ± 0 | 54 ± 1 | 1.99 ± 0.00 | +124.1 ± 26.0 | -67 ± 10 |
| 4 | 0.2 | least_loaded | 4431 | 12.7 ± 0.8 | 27.2 ± 2.0 | 64 ± 5 | 67 ± 0 | 66 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix:1.05 | 4441 | 10.4 ± 0.5 | 21.6 ± 1.2 | 80 ± 3 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | -2.3 ± 0.4 | +15 ± 3 |
| 4 | 0.2 | prefix:1.25 | 4445 | 10.3 ± 0.5 | 21.3 ± 1.0 | 80 ± 3 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -2.4 ± 0.3 | +16 ± 3 |
| 4 | 0.2 | prefix:2 | 3369 | 120.9 ± 14.4 | 199.7 ± 17.8 | 0 ± 0 | 60 ± 1 | 54 ± 1 | 1.99 ± 0.00 | +108.2 ± 13.8 | -64 ± 5 |
| 8 | 0.2 | least_loaded | 8837 | 13.6 ± 1.2 | 29.0 ± 2.2 | 58 ± 7 | 65 ± 0 | 63 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix:1.05 | 8869 | 10.2 ± 0.5 | 21.3 ± 0.9 | 80 ± 3 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.4 ± 0.8 | +22 ± 4 |
| 8 | 0.2 | prefix:1.25 | 8867 | 11.3 ± 0.7 | 23.5 ± 1.4 | 74 ± 4 | 75 ± 0 | 74 ± 0 | 1.16 ± 0.01 | -2.3 ± 0.5 | +16 ± 3 |
| 8 | 0.2 | prefix:2 | 6693 | 116.2 ± 14.8 | 199.0 ± 22.0 | 0 ± 0 | 60 ± 0 | 54 ± 1 | 2.01 ± 0.01 | +102.6 ± 13.8 | -58 ± 7 |

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.3 | least_loaded | 2934 | 57.4 ± 24.8 | 117.3 ± 45.1 | 7 ± 9 | 61 ± 2 | 57 ± 3 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.3 | prefix:1.05 | 2946 | 51.5 ± 29.6 | 107.6 ± 47.9 | 12 ± 12 | 63 ± 3 | 60 ± 4 | 1.01 ± 0.01 | -5.9 ± 6.2 | +5 ± 5 |
| 2 | 0.3 | prefix:1.25 | 2956 | 50.5 ± 30.3 | 106.4 ± 49.0 | 13 ± 14 | 63 ± 3 | 60 ± 5 | 1.01 ± 0.01 | -6.9 ± 6.9 | +6 ± 6 |
| 2 | 0.3 | prefix:2 | 2191 | 240.5 ± 40.6 | 373.5 ± 49.6 | 0 ± 0 | 60 ± 1 | 54 ± 0 | 1.98 ± 0.00 | +183.1 ± 16.9 | -7 ± 9 |
| 4 | 0.3 | least_loaded | 5628 | 50.8 ± 14.4 | 101.8 ± 21.3 | 6 ± 5 | 60 ± 1 | 56 ± 2 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix:1.05 | 5894 | 31.0 ± 22.9 | 73.3 ± 40.9 | 28 ± 25 | 66 ± 5 | 65 ± 7 | 1.02 ± 0.02 | -19.8 ± 12.2 | +22 ± 24 |
| 4 | 0.3 | prefix:1.25 | 5877 | 31.9 ± 23.1 | 75.5 ± 42.8 | 28 ± 26 | 66 ± 5 | 65 ± 7 | 1.02 ± 0.01 | -18.9 ± 12.8 | +22 ± 25 |
| 4 | 0.3 | prefix:2 | 4246 | 228.1 ± 20.2 | 358.0 ± 25.1 | 0 ± 0 | 60 ± 0 | 53 ± 0 | 2.00 ± 0.02 | +177.3 ± 11.2 | -6 ± 5 |
| 8 | 0.3 | least_loaded | 11367 | 58.7 ± 8.4 | 115.0 ± 12.7 | 3 ± 2 | 59 ± 0 | 54 ± 1 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix:1.05 | 11818 | 36.1 ± 18.3 | 85.3 ± 25.0 | 19 ± 12 | 64 ± 3 | 62 ± 4 | 1.03 ± 0.01 | -22.6 ± 10.4 | +16 ± 11 |
| 8 | 0.3 | prefix:1.25 | 10784 | 75.2 ± 13.1 | 137.5 ± 13.4 | 4 ± 3 | 61 ± 1 | 57 ± 1 | 1.16 ± 0.02 | +16.5 ± 5.0 | +0 ± 1 |
| 8 | 0.3 | prefix:2 | 8478 | 236.1 ± 13.3 | 364.2 ± 11.3 | 0 ± 0 | 60 ± 0 | 53 ± 0 | 2.02 ± 0.03 | +177.3 ± 4.9 | -3 ± 2 |

## Check against the GPU: one replica, the same arrivals as the replays, 120 s

Columns after the repeat number as above.

```text
rep 0 | 1 | 0.2 | least_loaded | 31 | 8.6 ± 0.0 | 15.5 ± 0.0 | 94 ± 0 | 74 ± 0 | 72 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
rep 0 | 1 | 0.3 | least_loaded | 54 | 14.4 ± 0.0 | 32.1 ± 0.0 | 54 ± 0 | 70 ± 0 | 73 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
rep 1 | 1 | 0.2 | least_loaded | 51 | 10.5 ± 0.0 | 18.2 ± 0.0 | 76 ± 0 | 75 ± 0 | 74 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
rep 1 | 1 | 0.3 | least_loaded | 57 | 16.0 ± 0.0 | 39.4 ± 0.0 | 46 ± 0 | 68 ± 0 | 72 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
rep 2 | 1 | 0.2 | least_loaded | 23 | 6.8 ± 0.0 | 12.0 ± 0.0 | 100 ± 0 | 76 ± 0 | 75 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
rep 2 | 1 | 0.3 | least_loaded | 46 | 10.8 ± 0.0 | 22.9 ± 0.0 | 63 ± 0 | 75 ± 0 | 74 ± 0 | 1.00 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
```
