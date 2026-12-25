# Routing policies on public traces (SIMULATED engines)

Traces: `conversation` and `toolagent` of Mooncake (Apache-2.0, github.com/kvcache-ai/Mooncake at 3cca71d,
`FAST25-release/traces`), 12,031 and 23,608 requests of one hour. Not copied here. sha256 starts with
b8cbb061 and 48a2db1a. Eight replicas; requests arrive as recorded, only faster. In time: first token within 5 s.
Capacity: the load with 90% in time, as a multiple of the recorded rate. ± is a 95% interval over five parts of
ten minutes each; differences are taken within a part.

ASSUMED engine: a whole H200, not measured. 700,000 KV tokens, 10 ms steps, 20,000 prefill tokens/s, which is
about eight times the 16 GB slice. The rows below the first six per trace change one assumption.

- `prefix:1.05`: this router's deployed policy, the longest match with at most 1.05 times the mean number of requests.
- `work:3000`: its new one. Uncached prompt still waiting, plus eight times what this request lacks, plus 3,000 tokens per request in flight; least wins.
- `loadaware:0.5`: production-stack's rule. `llmd`: llm-d's default weights; reads the engine's queue and memory without delay, which is kind to it.

| trace | KV tokens | prefill tok/s | policy | capacity, x recorded rate | against the router's policy | first token p99, s | cache hits |
|---|---:|---:|---|---:|---:|---:|---:|
| conversation | 700,000 | 20,000 | round_robin | 2.57 ± 0.15 | -27 ± 6% | 12.7 at 3x | 7% |
| conversation | 700,000 | 20,000 | least_loaded | 3.02 ± 0.06 | -15 ± 2% | 8.8 at 3x | 7% |
| conversation | 700,000 | 20,000 | prefix:1.05 | 3.54 ± 0.11 | – | 7.4 at 3x | 17% |
| conversation | 700,000 | 20,000 | loadaware:0.5 | 3.53 ± 0.16 | -0 ± 3% | 7.6 at 3x | 20% |
| conversation | 700,000 | 20,000 | llmd | 3.93 ± 0.25 | +11 ± 5% | 6.3 at 3x | 19% |
| conversation | 700,000 | 20,000 | work:3000 | 3.97 ± 0.24 | +12 ± 5% | 4.5 at 3x | 19% |
| conversation | 200,000 | 20,000 | prefix:1.05 | 2.30 ± 0.12 | – | 7.7 at 2x | 6% |
| conversation | 200,000 | 20,000 | llmd | 2.54 ± 0.02 | +11 ± 5% | 6.1 at 2x | 6% |
| conversation | 200,000 | 20,000 | work:3000 | 2.55 ± 0.02 | +11 ± 5% | 4.9 at 2x | 7% |
| conversation | 700,000 | 10,000 | prefix:1.05 | 1.09 ± 0.07 | – | 12.0 at 1x | 15% |
| conversation | 700,000 | 10,000 | llmd | 1.58 ± 0.11 | +45 ± 12% | 10.4 at 1x | 20% |
| conversation | 700,000 | 10,000 | work:3000 | 1.93 ± 0.09 | +77 ± 5% | 8.4 at 1x | 20% |
| toolagent | 700,000 | 20,000 | round_robin | 2.63 ± 0.05 | -33 ± 2% | 26.1 at 3.5x | 36% |
| toolagent | 700,000 | 20,000 | least_loaded | 3.43 ± 0.09 | -12 ± 3% | 9.4 at 3.5x | 37% |
| toolagent | 700,000 | 20,000 | prefix:1.05 | 3.92 ± 0.14 | – | 7.4 at 3.5x | 45% |
| toolagent | 700,000 | 20,000 | loadaware:0.5 | 3.94 ± 0.12 | +1 ± 3% | 7.2 at 3.5x | 47% |
| toolagent | 700,000 | 20,000 | llmd | 4.11 ± 0.07 | +5 ± 4% | 6.2 at 3.5x | 46% |
| toolagent | 700,000 | 20,000 | work:3000 | 4.11 ± 0.09 | +5 ± 4% | 3.7 at 3.5x | 46% |
| toolagent | 200,000 | 20,000 | prefix:1.05 | 2.50 ± 0.03 | – | 7.2 at 2x | 36% |
| toolagent | 200,000 | 20,000 | llmd | 2.58 ± 0.03 | +3 ± 1% | 5.8 at 2x | 37% |
| toolagent | 200,000 | 20,000 | work:3000 | 2.56 ± 0.02 | +2 ± 1% | 3.5 at 2x | 37% |
| toolagent | 700,000 | 10,000 | prefix:1.05 | 1.50 ± 0.09 | – | 10.4 at 1.25x | 44% |
| toolagent | 700,000 | 10,000 | llmd | 1.88 ± 0.10 | +25 ± 5% | 9.7 at 1.25x | 46% |
| toolagent | 700,000 | 10,000 | work:3000 | 2.03 ± 0.01 | +36 ± 8% | 6.1 at 1.25x | 47% |
| conversation | 700,000 | 40,000 | prefix:1.05 | 6.97 ± 0.40 | – | 5.1 at 6x | 19% |
| conversation | 700,000 | 40,000 | llmd | 7.19 ± 0.17 | +3 ± 4% | 3.7 at 6x | 19% |
| conversation | 700,000 | 40,000 | work:3000 | 7.21 ± 0.15 | +4 ± 5% | 2.7 at 6x | 19% |
| toolagent | 700,000 | 40,000 | prefix:1.05 | 7.35 ± 0.18 | – | 5.8 at 7x | 45% |
| toolagent | 700,000 | 40,000 | llmd | 7.58 ± 0.38 | +3 ± 3% | 4.1 at 7x | 46% |
| toolagent | 700,000 | 40,000 | work:3000 | 7.47 ± 0.43 | +2 ± 3% | 2.8 at 7x | 45% |

**What the result depends on** (a reviewer's points, checked):

- The assumed prefill speed. At 40,000 tokens/s, added after the other rows, `work` and `prefix` carry the same load within the noise; only the p99 of the first token still differs.
- The goal of 90%. With 80% in time `work` carries 4 and 2% more, with 95% 32 and 15% more.
- Staying below capacity. Past it `work` is worse. In time at 4.5 times the recorded rate: 33% (`prefix`), 23% (`llmd`), 21% (`work`) for conversation, and 61, 68 and 46% for toolagent. No run here refuses requests, which is what should happen at such a load.

Settings were chosen on part 0 only (four to six values per policy; `llmd` has its defaults). The prediction and
what changed after it: [prediction.md](prediction.md). All four predictions held.

**The first version of `work` had no term for requests in flight.** It had the same capacity on these traces
(3.96 and 4.13), and on our own traffic 0% of the turns were in time against 96% (eight replicas, 0.2 sessions/s):
our prefills are short, so the waiting work was always near zero, and every request went to the replica with the cache.
The 3,000 tokens were then chosen on part 0 and on other arrivals of our traffic; parts 1 to 5 were run once more for it.

## On our own traffic

The published trace shape, five arrival sequences that were not used for choosing.

### The deployed engine (n-gram speculation, 20 ms steps, 32,368 KV tokens)

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 4460 | 8.6 ± 0.7 | 18.9 ± 1.3 | 88 ± 3 | 0 ± 0 | 68 ± 0 | 66 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4474 | 7.2 ± 0.4 | 15.3 ± 0.7 | 94 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.01 | -1.4 ± 0.4 | +7 ± 2 |
| 4 | 0.2 | work | 4474 | 7.1 ± 0.5 | 15.1 ± 0.7 | 95 ± 1 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.04 ± 0.01 | -1.5 ± 0.3 | +7 ± 2 |
| 4 | 0.3 | least_loaded | 5969 | 37.2 ± 17.4 | 84.8 ± 39.4 | 21 ± 24 | 0 ± 0 | 62 ± 4 | 62 ± 2 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 6583 | 11.2 ± 1.2 | 24.4 ± 3.2 | 74 ± 8 | 0 ± 0 | 74 ± 0 | 73 ± 0 | 1.01 ± 0.00 | -25.9 ± 16.2 | +54 ± 18 |
| 4 | 0.3 | work | 6589 | 11.0 ± 1.1 | 23.8 ± 2.7 | 75 ± 7 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -26.2 ± 16.3 | +55 ± 18 |
| 8 | 0.2 | least_loaded | 8560 | 8.8 ± 0.6 | 19.5 ± 1.1 | 87 ± 3 | 0 ± 0 | 65 ± 0 | 64 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 8572 | 6.8 ± 0.3 | 14.4 ± 0.7 | 96 ± 1 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.02 ± 0.00 | -2.0 ± 0.3 | +9 ± 3 |
| 8 | 0.2 | work | 8581 | 6.8 ± 0.3 | 14.3 ± 0.6 | 96 ± 1 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.04 ± 0.01 | -2.0 ± 0.3 | +9 ± 3 |
| 8 | 0.3 | least_loaded | 11810 | 34.6 ± 7.2 | 81.4 ± 14.7 | 15 ± 5 | 0 ± 0 | 60 ± 1 | 60 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 13025 | 10.5 ± 0.7 | 22.6 ± 2.2 | 78 ± 5 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -24.1 ± 6.6 | +63 ± 4 |
| 8 | 0.3 | work | 13025 | 10.5 ± 0.6 | 22.5 ± 2.1 | 79 ± 4 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.03 ± 0.02 | -24.1 ± 6.7 | +64 ± 5 |

### The default engine (30 ms steps, 30,304 KV tokens)

| replicas | sessions/s each | policy | turns | turn p50 s | turn p95 s | turns <= 15 s % | refused % | prefix hit % | hit % the router expected | busiest / mean load | p50 change s | SLO change, points |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.2 | least_loaded | 4442 | 12.8 ± 1.1 | 27.2 ± 2.2 | 64 ± 7 | 0 ± 0 | 68 ± 0 | 66 ± 0 | 1.01 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.2 | prefix | 4459 | 10.5 ± 0.6 | 22.0 ± 1.1 | 79 ± 3 | 0 ± 0 | 75 ± 0 | 73 ± 0 | 1.01 ± 0.01 | -2.3 ± 0.5 | +16 ± 4 |
| 4 | 0.2 | work | 4466 | 10.3 ± 0.6 | 21.7 ± 1.0 | 80 ± 4 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.00 | -2.5 ± 0.5 | +16 ± 3 |
| 4 | 0.3 | least_loaded | 5621 | 60.0 ± 17.7 | 140.0 ± 35.7 | 6 ± 6 | 0 ± 0 | 60 ± 1 | 61 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 4 | 0.3 | prefix | 5782 | 47.1 ± 23.1 | 113.2 ± 50.2 | 18 ± 19 | 0 ± 0 | 63 ± 4 | 69 ± 2 | 1.02 ± 0.01 | -12.9 ± 6.0 | +11 ± 13 |
| 4 | 0.3 | work | 5781 | 47.6 ± 23.9 | 113.9 ± 54.3 | 18 ± 21 | 0 ± 0 | 64 ± 4 | 69 ± 2 | 1.02 ± 0.01 | -12.5 ± 6.3 | +12 ± 15 |
| 8 | 0.2 | least_loaded | 8548 | 13.2 ± 0.8 | 28.3 ± 2.1 | 62 ± 5 | 0 ± 0 | 65 ± 0 | 63 ± 0 | 1.02 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.2 | prefix | 8572 | 10.0 ± 0.4 | 21.0 ± 1.0 | 82 ± 3 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.02 ± 0.01 | -3.2 ± 0.4 | +20 ± 3 |
| 8 | 0.2 | work | 8574 | 10.0 ± 0.4 | 21.0 ± 1.3 | 82 ± 2 | 0 ± 0 | 75 ± 0 | 74 ± 0 | 1.03 ± 0.01 | -3.2 ± 0.4 | +21 ± 3 |
| 8 | 0.3 | least_loaded | 11101 | 60.2 ± 5.7 | 139.3 ± 14.7 | 3 ± 2 | 0 ± 0 | 59 ± 0 | 58 ± 0 | 1.03 ± 0.01 | +0.0 ± 0.0 | +0 ± 0 |
| 8 | 0.3 | prefix | 11620 | 34.8 ± 11.9 | 92.4 ± 26.0 | 21 ± 9 | 0 ± 0 | 64 ± 2 | 70 ± 1 | 1.03 ± 0.01 | -25.3 ± 7.6 | +18 ± 8 |
| 8 | 0.3 | work | 11673 | 33.8 ± 13.5 | 89.4 ± 28.9 | 22 ± 10 | 0 ± 0 | 64 ± 2 | 69 ± 1 | 1.04 ± 0.01 | -26.4 ± 10.3 | +19 ± 9 |

Reproduce: download a trace, then
`cd backend && python -m scripts.public_trace_sim conversation_trace.jsonl --part 1,2,3,4,5 --load 1,1.5,2,2.5,3,3.5,4,4.5,5,6 --out rows.jsonl`
and `python -m scripts.public_trace_sim rows.jsonl --table`.
