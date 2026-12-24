# Canary drill, 2026-12-24: SIMULATED engines, real router

`python -m scripts.canary_drill run`: two old engines, one new engine, HTTP on a laptop. A second run gave the same verdicts within 1 s.

| new version | verdict | answered by it | failed for the client | slowest answer |
|---|---|---:|---:|---:|
| as good as the old one | kept | 24 | 0 of 273 | 3.5 s |
| 30% of its requests fail | stopped after 13 s | 9 | 3 of 287 | 3.5 s |
| 3 times slower | stopped after 48 s | 21 | 0 of 276 | 10.8 s |
| hangs, /health stays 200 | stopped after 22 s | 0 | 0 of 282 | 24.1 s |

`python -m scripts.canary_drill odds`: the rule alone on random numbers, 300 rollouts per row, 5% share. First-byte times are log-normal (sigma 0.6).

| old fails | new fails | new is slower | stopped within 500 attempts | median attempts |
|---:|---:|---:|---:|---:|
| 1% | 1% | 1x | 0% | – |
| 3% | 3% | 1x | 4% | 316 |
| 1% | 5% | 1x | 92% | 143 |
| 1% | 10% | 1x | 100% | 47 |
| 1% | 30% | 1x | 100% | 10 |
| 1% | 1% | 1.5x | 10% | 24 |
| 1% | 1% | 2x | 100% | 21 |

The first rule (3 failures, and 5 points more than the old version, in a window of 50) stopped 24% of equally good versions at 1% failures and 96% at 3%, over 500 attempts (400 rollouts per row).
