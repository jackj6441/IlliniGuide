# Routing policies on simulated engines

The first two sections were made again on 2026-12-24 after the simulator learned vLLM's second waiting queue (requests that need a grammar go first). At 0.2 sessions/s nothing moved by more than 2 points; at 0.3 all policies got slower. The tuning runs below are from before that change.

## Reported (repeats 200-204)

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=2600.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.2 | round_robin | 2157 | 13.3 ± 2.0 | 32.7 ± 7.2 | 59 ± 12 | 67 ± 1 | 65 ± 1 | 1.02 ± 0.02 | +1.7 ± 1.0 | -11 ± 6 |
| 2 | 0.2 | least_loaded | 2158 | 11.6 ± 1.1 | 25.7 ± 3.4 | 70 ± 7 | 71 ± 1 | 69 ± 1 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.2 | prefix | 2164 | 10.4 ± 0.8 | 22.2 ± 1.9 | 78 ± 4 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.01 | -1.1 ± 0.5 | +8 ± 3 |
| 2 | 0.3 | round_robin | 2768 | 57.9 ± 14.6 | 130.9 ± 28.3 | 6 ± 4 | 59 ± 1 | 60 ± 1 | 1.02 ± 0.01 | +5.0 ± 8.0 | -1 ± 7 |
| 2 | 0.3 | least_loaded | 2793 | 53.0 ± 18.5 | 121.8 ± 37.3 | 7 ± 6 | 60 ± 1 | 64 ± 1 | 1.01 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | 0.3 | prefix | 2857 | 40.6 ± 26.8 | 100.8 ± 45.8 | 17 ± 14 | 63 ± 3 | 69 ± 1 | 1.01 ± 0.01 | -12.4 ± 11.4 | +9 ± 10 |
| 4 | 0.2 | round_robin | 4370 | 16.5 ± 3.5 | 41.7 ± 11.8 | 45 ± 15 | 62 ± 1 | 60 ± 1 | 1.04 ± 0.03 | +3.7 ± 2.5 | -19 ± 8 |
| 4 | 0.2 | least_loaded | 4442 | 12.8 ± 1.1 | 27.2 ± 2.2 | 64 ± 7 | 68 ± 0 | 66 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4459 | 10.5 ± 0.6 | 22.0 ± 1.1 | 79 ± 3 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | -2.3 ± 0.5 | +16 ± 4 |
| 4 | 0.3 | round_robin | 5536 | 66.7 ± 12.1 | 155.5 ± 21.7 | 3 ± 3 | 58 ± 0 | 56 ± 0 | 1.03 ± 0.01 | +6.7 ± 6.2 | -3 ± 3 |
| 4 | 0.3 | least_loaded | 5621 | 60.0 ± 17.7 | 140.0 ± 35.7 | 6 ± 6 | 60 ± 1 | 61 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 5782 | 47.1 ± 23.1 | 113.2 ± 50.2 | 18 ± 19 | 63 ± 4 | 69 ± 2 | 1.02 ± 0.01 | -12.9 ± 6.0 | +11 ± 13 |
| 8 | 0.2 | round_robin | 8504 | 16.9 ± 1.9 | 38.7 ± 4.6 | 42 ± 8 | 59 ± 0 | 57 ± 1 | 1.04 ± 0.01 | +3.7 ± 1.1 | -20 ± 3 |
| 8 | 0.2 | least_loaded | 8548 | 13.2 ± 0.8 | 28.3 ± 2.1 | 62 ± 5 | 65 ± 0 | 63 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 8572 | 10.0 ± 0.4 | 21.0 ± 1.0 | 82 ± 3 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.2 ± 0.4 | +20 ± 3 |
| 8 | 0.3 | round_robin | 10999 | 66.6 ± 5.5 | 152.6 ± 10.4 | 2 ± 1 | 57 ± 0 | 53 ± 0 | 1.05 ± 0.02 | +6.4 ± 3.2 | -1 ± 1 |
| 8 | 0.3 | least_loaded | 11101 | 60.2 ± 5.7 | 139.3 ± 14.7 | 3 ± 2 | 59 ± 0 | 58 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 11620 | 34.8 ± 11.9 | 92.4 ± 26.0 | 21 ± 9 | 64 ± 2 | 70 ± 1 | 1.03 ± 0.01 | -25.3 ± 7.6 | +18 ± 8 |

## Other prefill speeds, 4 replicas

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=1300.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 3615 | 74.7 ± 33.2 | 172.6 ± 59.3 | 4 ± 4 | 61 ± 2 | 62 ± 1 | 1.03 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 3865 | 45.7 ± 32.6 | 128.9 ± 74.0 | 15 ± 13 | 66 ± 4 | 71 ± 2 | 1.03 ± 0.03 | -29.0 ± 14.7 | +10 ± 10 |

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=5200.0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 4473 | 8.4 ± 0.3 | 17.7 ± 0.7 | 89 ± 1 | 67 ± 0 | 66 ± 0 | 1.01 ± 0.00 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4474 | 7.8 ± 0.2 | 16.2 ± 0.3 | 92 ± 1 | 75 ± 0 | 74 ± 0 | 1.01 ± 0.01 | -0.7 ± 0.2 | +3 ± 1 |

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
