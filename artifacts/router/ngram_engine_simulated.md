# Routing in front of the deployed engine (SIMULATED)

The deployed engine: n-gram speculation, `--max-num-seqs 32`, 32,368 KV tokens. `step_ms` 20 is the best of 16, 18, 20, 22 and 24 against the GPU replays in [steady.md](../agent_serving/steady.md), with the same arrivals (one replica, 300 s, 3 repeats). The same data chose and checks it, so this shows the fit, not a prediction:

| sessions/s | turn p50, GPU / simulated | p95 | turns <= 15 s |
|---:|---:|---:|---:|
| 0.2 | 6.7 / 6.9 s | 12.1 / 14.2 s | 99 / 96% |
| 0.25 | 11.0 / 10.8 s | 20.5 / 21.5 s | 77 / 75% |
| 0.3 | 22.5 / 24.2 s | 46.7 / 58.1 s | 28 / 25% |

## Load at which routing matters

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200), 1 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.2 | prefix | 8572 | 6.8 ± 0.3 | 14.4 ± 0.7 | 96 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.00 | -2.0 ± 0.3 | +9 ± 3 |
| 8 | 0.2 | least_loaded | 8560 | 8.8 ± 0.6 | 19.5 ± 1.1 | 87 ± 3 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.22 | prefix | 9360 | 7.3 ± 0.1 | 15.2 ± 0.1 | 95 ± 0 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -2.5 ± 0.2 | +12 ± 1 |
| 8 | 0.22 | least_loaded | 9348 | 9.8 ± 0.3 | 21.0 ± 0.7 | 83 ± 1 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.24 | prefix | 10426 | 8.0 ± 0.3 | 16.8 ± 0.7 | 92 ± 2 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.7 ± 0.9 | +21 ± 6 |
| 8 | 0.24 | least_loaded | 10379 | 11.7 ± 1.2 | 25.3 ± 2.3 | 70 ± 8 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.26 | prefix | 11531 | 8.9 ± 0.5 | 19.0 ± 1.4 | 87 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.03 ± 0.01 | -8.4 ± 8.5 | +39 ± 18 |
| 8 | 0.26 | least_loaded | 11251 | 17.3 ± 9.0 | 38.7 ± 20.0 | 48 ± 22 | 0 ± 0 | 64 ± 3 | 62 ± 2 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.28 | prefix | 11959 | 9.3 ± 0.6 | 19.9 ± 1.6 | 85 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -10.9 ± 8.9 | +50 ± 18 |
| 8 | 0.28 | least_loaded | 11542 | 20.3 ± 9.4 | 45.7 ± 20.7 | 35 ± 21 | 0 ± 0 | 63 ± 3 | 61 ± 2 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 13025 | 10.5 ± 0.7 | 22.6 ± 2.2 | 78 ± 5 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -24.1 ± 6.6 | +63 ± 4 |
| 8 | 0.3 | least_loaded | 11810 | 34.6 ± 7.2 | 81.4 ± 14.7 | 15 ± 5 | 0 ± 0 | 60 ± 1 | 60 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |

## Several router pods

Each pod remembers and counts only its own requests. Changes against another policy were not computed.

| pods | entry | replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | random | 8 | 0.2 | prefix | 8579 | 8.6 ± 0.6 | 18.5 ± 1.5 | 89 ± 3 | 0 ± 0 | 67 ± 0 | 64 ± 0 | 1.03 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | random | 8 | 0.3 | prefix | 11941 | 29.7 ± 7.9 | 73.4 ± 18.4 | 20 ± 9 | 0 ± 0 | 61 ± 1 | 61 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | sticky | 8 | 0.2 | prefix | 8569 | 6.9 ± 0.3 | 14.5 ± 0.7 | 96 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 2 | sticky | 8 | 0.3 | prefix | 13014 | 10.7 ± 0.7 | 23.3 ± 2.8 | 77 ± 5 | 0 ± 0 | 74 ± 1 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 3 | random | 8 | 0.2 | prefix | 8552 | 9.4 ± 0.6 | 20.2 ± 1.9 | 85 ± 4 | 0 ± 0 | 64 ± 0 | 60 ± 0 | 1.03 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 3 | random | 8 | 0.3 | prefix | 11704 | 38.0 ± 6.4 | 88.1 ± 12.9 | 12 ± 5 | 0 ± 0 | 59 ± 0 | 58 ± 0 | 1.04 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 3 | sticky | 8 | 0.2 | prefix | 8574 | 7.0 ± 0.3 | 14.7 ± 0.8 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.04 ± 0.02 | +0.0 ± 0.0 | +0 ± 0 |
| 3 | sticky | 8 | 0.3 | prefix | 13018 | 10.7 ± 0.6 | 23.1 ± 2.4 | 77 ± 5 | 0 ± 0 | 74 ± 1 | 73 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
