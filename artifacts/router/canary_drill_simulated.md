# Canary drill, 2026-12-24: SIMULATED engines, real router

`python -m scripts.canary_drill run`: two old engines, one new engine, HTTP on a laptop. The table is the latest run. An earlier run of the four shared rows gave the same verdicts; the version with 30% failures was stopped after 13 s instead of 5 s, because its failures are random.

| new version | verdict | answered by it | failed for the client | slowest answer |
|---|---|---:|---:|---:|
| as good as the old one | kept | 24 | 0 of 275 | 3.5 s |
| 30% of its requests fail | stopped after 5 s | 6 | 3 of 291 | 3.5 s |
| 3 times slower | stopped after 47 s | 21 | 0 of 279 | 10.8 s |
| so slow that clients give up after 30 s | stopped after 88 s | 0 | 24 of 277 | 30.0 s |
| hangs, /health stays 200 | stopped after 23 s | 0 | 0 of 287 | 24.2 s |
| good, but one client retries a bad request (116 times 400) | kept | 24 | 0 of 275 | 3.5 s |

Requests are sent for 60 s; a stop after 88 s means that the clients were still waiting then.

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
