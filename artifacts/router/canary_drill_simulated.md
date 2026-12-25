# Canary drill, 2026-12-24: SIMULATED engines, real router

`python -m scripts.canary_drill run`: two old engines, one new engine, HTTP on a laptop, 10% of the requests to the new version, 5 requests/s. Latest of three runs with the same verdicts. How soon a version with random failures is stopped varies: 5 to 13 s for the second row, 3 to 25 s for the third.

| new version | verdict | answered by it | failed for the client | slowest answer |
|---|---|---:|---:|---:|
| as good as the old one | kept | 24 | 0 of 275 | 3.5 s |
| 30% of its requests fail | stopped after 5 s | 6 | 3 of 291 | 3.5 s |
| 30% of its streams end in an error, status 200 | stopped after 25 s | 14 | 3 of 285 | 3.5 s |
| 3 times slower | stopped after 48 s | 21 | 0 of 276 | 10.7 s |
| so slow that clients give up | stopped after 89 s | 0 | 24 of 276 | 30.0 s |
| hangs, /health stays 200 | stopped after 22 s | 0 | 0 of 285 | 23.8 s |
| good, but one client retries a bad request (116 times 400) | kept | 24 | 0 of 276 | 3.5 s |

Requests are sent for 60 s; a stop after 89 s means that the clients were still waiting then. These runs were made before a slowdown also had to be at least 0.2 s (`MIN_EXTRA_S`); every slow version here was slower by more than that.

`python -m scripts.canary_drill odds`: the rule alone on random numbers, 300 rollouts per row, 5% share. First-byte times are log-normal (sigma 0.6). During the first "peak" requests both versions are 4 times slower and fail 10 points more.

| old fails | new fails | new is slower | peak, requests | stopped within 300 attempts | within 500 | median attempts |
|---:|---:|---:|---:|---:|---:|---:|
| 1% | 1% | 1x | – | 0% | 0% | – |
| 3% | 3% | 1x | – | 1% | 2% | 325 |
| 1% | 5% | 1x | – | 77% | 91% | 146 |
| 3% | 10% | 1x | – | 94% | 100% | 96 |
| 1% | 10% | 1x | – | 100% | 100% | 47 |
| 1% | 30% | 1x | – | 100% | 100% | 10 |
| 1% | 1% | 1.5x | – | 8% | 9% | 23 |
| 1% | 1% | 2x | – | 99% | 100% | 21 |
| 1% | 1% | 1x | 500 | 0% | 0% | – |
| 1% | 1% | 1x | 1000 | 0% | 0% | – |
| 1% | 1% | 1x | 1500 | 0% | 0% | – |
| 1% | 1% | 1x | 4000 | 0% | 0% | – |
| 1% | 10% | 1x | 1500 | 100% | 100% | 128 |

Earlier versions of the rule:

- 3 failures, and 5 points more than the old version, in a window of 50: stopped 24% of equally good versions at 1% failures and 96% at 3%, over 500 attempts (400 rollouts per row).
- The binomial test with the last 500 attempts of the old version and the last 100 of the new one: with a peak of 500, 1,000, 1,500 and 4,000 requests it stopped 44%, 100%, 100% and 100% of equally good versions (300 rollouts each).
