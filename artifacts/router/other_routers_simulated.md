# Our policy against the rules of llm-d and production-stack (SIMULATED)

`scripts/other_routers.py` holds the rules, written again from the source of llm-d-router v1.1.0 (default profile) and vLLM production-stack 0.1.14. Only the choice of a replica is compared, not the products: `loadaware` gets the prefix memory of our router here, where production-stack asks an LMCache controller and calls `/tokenize` for every request. Same arrivals for every policy, 600 s, 5 repeats.

## Default engine: 30 ms per step

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200); Settings(kv_tokens=30304, step_ms=30.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | prefix | 4459 | 10.5 ± 0.6 | 22.0 ± 1.1 | 79 ± 3 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | -2.3 ± 0.5 | +16 ± 4 |
| 4 | 0.2 | least_loaded | 4442 | 12.8 ± 1.1 | 27.2 ± 2.2 | 64 ± 7 | 0 ± 0 | 68 ± 0 | 66 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | llmd | 4484 | 10.8 ± 0.3 | 22.0 ± 0.5 | 78 ± 2 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.08 ± 0.06 | -2.0 ± 1.0 | +14 ± 6 |
| 4 | 0.2 | stack_loadaware | 4466 | 10.5 ± 0.7 | 22.1 ± 1.2 | 79 ± 4 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.02 | -2.3 ± 0.5 | +16 ± 4 |
| 4 | 0.2 | stack_prefix | 2332 | 375.0 ± 27.0 | 439.1 ± 107.6 | 0 ± 0 | 0 ± 0 | 60 ± 0 | 62 ± 1 | 3.97 ± 0.00 | +362.3 ± 26.0 | -64 ± 7 |
| 4 | 0.2 | stack_session | 4440 | 11.2 ± 0.7 | 29.7 ± 4.9 | 71 ± 6 | 0 ± 0 | 74 ± 1 | 74 ± 0 | 1.08 ± 0.04 | -1.5 ± 0.7 | +7 ± 6 |
| 4 | 0.3 | prefix | 5782 | 47.1 ± 23.1 | 113.2 ± 50.2 | 18 ± 19 | 0 ± 0 | 63 ± 4 | 69 ± 2 | 1.02 ± 0.01 | -12.9 ± 6.0 | +11 ± 13 |
| 4 | 0.3 | least_loaded | 5621 | 60.0 ± 17.7 | 140.0 ± 35.7 | 6 ± 6 | 0 ± 0 | 60 ± 1 | 61 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | llmd | 5767 | 49.4 ± 26.0 | 115.6 ± 56.6 | 17 ± 21 | 0 ± 0 | 63 ± 5 | 67 ± 3 | 1.03 ± 0.02 | -10.6 ± 8.5 | +11 ± 15 |
| 4 | 0.3 | stack_loadaware | 5816 | 46.2 ± 23.8 | 107.8 ± 54.8 | 20 ± 23 | 0 ± 0 | 65 ± 6 | 70 ± 3 | 1.02 ± 0.01 | -13.8 ± 6.3 | +14 ± 17 |
| 4 | 0.3 | stack_prefix | 2946 | 528.6 ± 31.8 | 660.4 ± 136.7 | 0 ± 0 | 0 ± 0 | 60 ± 0 | 58 ± 1 | 3.97 ± 0.00 | +468.6 ± 14.6 | -6 ± 6 |
| 4 | 0.3 | stack_session | 5666 | 49.2 ± 19.3 | 133.8 ± 20.4 | 16 ± 14 | 0 ± 0 | 63 ± 3 | 69 ± 1 | 1.03 ± 0.01 | -10.8 ± 2.9 | +10 ± 8 |
| 8 | 0.2 | prefix | 8572 | 10.0 ± 0.4 | 21.0 ± 1.0 | 82 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.2 ± 0.4 | +20 ± 3 |
| 8 | 0.2 | least_loaded | 8548 | 13.2 ± 0.8 | 28.3 ± 2.1 | 62 ± 5 | 0 ± 0 | 65 ± 0 | 63 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | llmd | 8636 | 10.8 ± 0.3 | 22.0 ± 1.1 | 77 ± 2 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.13 ± 0.08 | -2.4 ± 0.8 | +16 ± 6 |
| 8 | 0.2 | stack_loadaware | 8563 | 10.0 ± 0.3 | 21.0 ± 1.1 | 82 ± 2 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.04 ± 0.01 | -3.2 ± 0.5 | +20 ± 3 |
| 8 | 0.2 | stack_prefix | 3448 | 663.0 ± 30.1 | 757.9 ± 48.9 | 0 ± 0 | 0 ± 0 | 61 ± 0 | 56 ± 1 | 7.93 ± 0.00 | +649.8 ± 29.3 | -62 ± 5 |
| 8 | 0.2 | stack_session | 8530 | 11.3 ± 0.3 | 33.2 ± 3.8 | 70 ± 2 | 0 ± 0 | 74 ± 1 | 74 ± 0 | 1.18 ± 0.04 | -1.9 ± 0.5 | +8 ± 5 |
| 8 | 0.3 | prefix | 11620 | 34.8 ± 11.9 | 92.4 ± 26.0 | 21 ± 9 | 0 ± 0 | 64 ± 2 | 70 ± 1 | 1.03 ± 0.01 | -25.3 ± 7.6 | +18 ± 8 |
| 8 | 0.3 | least_loaded | 11101 | 60.2 ± 5.7 | 139.3 ± 14.7 | 3 ± 2 | 0 ± 0 | 59 ± 0 | 58 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | llmd | 11484 | 44.7 ± 20.5 | 109.3 ± 42.7 | 15 ± 16 | 0 ± 0 | 63 ± 4 | 67 ± 2 | 1.07 ± 0.02 | -15.4 ± 15.6 | +11 ± 14 |
| 8 | 0.3 | stack_loadaware | 11682 | 32.8 ± 11.8 | 88.1 ± 26.3 | 23 ± 10 | 0 ± 0 | 65 ± 2 | 70 ± 1 | 1.02 ± 0.01 | -27.4 ± 8.0 | +19 ± 9 |
| 8 | 0.3 | stack_prefix | 4814 | 978.0 ± 36.4 | 1470.9 ± 42.4 | 0 ± 0 | 0 ± 0 | 61 ± 0 | 54 ± 0 | 7.93 ± 0.00 | +917.8 ± 33.0 | -3 ± 2 |
| 8 | 0.3 | stack_session | 11260 | 49.1 ± 7.1 | 136.3 ± 14.5 | 16 ± 4 | 0 ± 0 | 63 ± 1 | 69 ± 0 | 1.08 ± 0.03 | -11.0 ± 6.4 | +12 ± 3 |

## Deployed engine: n-gram speculation, 20 ms per step, 32,368 KV tokens

How well this fits the GPU: [ngram_engine_simulated.md](ngram_engine_simulated.md).

SIMULATED engines, real routing code. Mean ± 95% interval over 5 arrival sequences of 600 s (from repeat 200), 1 router pod(s); Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0). The last two columns are differences from least_loaded within the same arrivals.

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.2 | prefix | 8572 | 6.8 ± 0.3 | 14.4 ± 0.7 | 96 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.00 | -2.0 ± 0.3 | +9 ± 3 |
| 8 | 0.2 | least_loaded | 8560 | 8.8 ± 0.6 | 19.5 ± 1.1 | 87 ± 3 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | llmd | 8642 | 8.4 ± 1.0 | 17.0 ± 2.0 | 91 ± 5 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.29 ± 0.15 | -0.5 ± 1.2 | +4 ± 6 |
| 8 | 0.2 | stack_loadaware | 8574 | 6.9 ± 0.3 | 14.5 ± 0.7 | 96 ± 1 | 0 ± 0 | 74 ± 0 | 73 ± 0 | 1.04 ± 0.01 | -2.0 ± 0.3 | +9 ± 2 |
| 8 | 0.2 | stack_prefix | 3533 | 616.6 ± 26.1 | 691.3 ± 43.9 | 0 ± 0 | 0 ± 0 | 61 ± 0 | 56 ± 1 | 7.93 ± 0.00 | +607.8 ± 25.6 | -87 ± 3 |
| 8 | 0.2 | stack_session | 8576 | 7.6 ± 0.3 | 17.6 ± 1.1 | 91 ± 2 | 0 ± 0 | 76 ± 0 | 74 ± 0 | 1.18 ± 0.04 | -1.2 ± 0.3 | +4 ± 3 |
| 8 | 0.3 | prefix | 13025 | 10.5 ± 0.7 | 22.6 ± 2.2 | 78 ± 5 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -24.1 ± 6.6 | +63 ± 4 |
| 8 | 0.3 | least_loaded | 11810 | 34.6 ± 7.2 | 81.4 ± 14.7 | 15 ± 5 | 0 ± 0 | 60 ± 1 | 60 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | llmd | 13065 | 11.3 ± 0.8 | 23.4 ± 2.8 | 74 ± 7 | 0 ± 0 | 74 ± 2 | 73 ± 1 | 1.07 ± 0.02 | -23.3 ± 6.5 | +59 ± 4 |
| 8 | 0.3 | stack_loadaware | 13023 | 10.5 ± 0.7 | 22.4 ± 2.1 | 79 ± 4 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.03 ± 0.01 | -24.2 ± 6.7 | +64 ± 4 |
| 8 | 0.3 | stack_prefix | 4814 | 887.1 ± 35.2 | 1301.8 ± 49.4 | 0 ± 0 | 0 ± 0 | 61 ± 0 | 55 ± 0 | 7.93 ± 0.00 | +852.5 ± 28.8 | -15 ± 5 |
| 8 | 0.3 | stack_session | 12127 | 18.6 ± 4.4 | 91.7 ± 21.2 | 43 ± 8 | 0 ± 0 | 67 ± 2 | 71 ± 1 | 1.09 ± 0.03 | -16.1 ± 4.7 | +28 ± 6 |
