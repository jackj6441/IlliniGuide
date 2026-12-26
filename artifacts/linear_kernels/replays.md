# Recorded agent traffic against four kernels

Qwen3-14B-AWQ on a 16 GB slice of an H200, `--max-num-seqs 32`, n-gram speculation, 300 s after a ramp of 90 s, 3 repeats, the same arrivals for all. Differences are paired with the deployed vLLM 0.19.1 (`ngram_seqs32`, measured on 2026-12-24); the others are 0.35.0. A cell shows the mean and, in brackets, the difference with its 95% interval; bold when the interval excludes zero. SLO points: % of turns that end within 15 s. Acceptance cannot be compared between the versions.

**0.3 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | acceptance % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.19.1 machete | 325 | 0 | 22.5 | 46.7 | 28 | 1.50 | 0.54 | 8.11 | 66 | 39 | 100 |
| machete | 309 | 0 | 28.2 (+5.7 ± 7.9) | 56.0 (+9.2 ± 11.5) | 16 (**-12 ± 7**) | 3.53 (**+2.02 ± 1.37**) | 0.81 (**+0.27 ± 0.06**) | 8.81 (**+0.69 ± 0.32**) | 64 | 14 | 100 |
| humming_f16 | 315 | 0 | 26.7 (+4.2 ± 8.2) | 53.0 (+6.3 ± 9.9) | 21 (**-7 ± 4**) | 2.96 (**+1.46 ± 1.21**) | 0.81 (**+0.27 ± 0.04**) | 8.52 (**+0.41 ± 0.16**) | 65 | 14 | 100 |
| humming_fp8 | 360 | 0 | 8.6 (**-13.9 ± 3.8**) | 16.0 (**-30.8 ± 3.5**) | 92 (**+64 ± 11**) | 0.00 (**-1.50 ± 0.71**) | 0.33 (**-0.21 ± 0.04**) | 3.37 (**-4.74 ± 1.04**) | 76 | 14 | 96 |

**0.25 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | acceptance % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.19.1 machete | 281 | 0 | 11.0 | 20.5 | 77 | 0.03 | 0.35 | 4.59 | 76 | 39 | 95 |
| machete | 275 | 0 | 13.4 (+2.4 ± 3.0) | 25.8 (+5.3 ± 5.7) | 57 (**-20 ± 8**) | 0.32 (+0.29 ± 1.28) | 0.51 (+0.16 ± 0.25) | 5.71 (+1.12 ± 1.18) | 74 | 14 | 100 |
| humming_f16 | 281 | 0 | 12.1 (**+1.0 ± 0.6**) | 22.3 (+1.8 ± 2.6) | 71 (-6 ± 7) | 0.11 (+0.08 ± 0.38) | 0.47 (+0.12 ± 0.17) | 4.97 (+0.38 ± 0.77) | 74 | 14 | 98 |
| humming_fp8 | 291 | 0 | 7.3 (**-3.7 ± 0.9**) | 13.1 (**-7.4 ± 2.5**) | 98 (**+21 ± 10**) | 0.00 (-0.03 ± 0.09) | 0.31 (**-0.04 ± 0.01**) | 2.81 (**-1.78 ± 1.08**) | 76 | 15 | 75 |

## GSM8K, 1,319 questions, greedy, no thinking; pairs with 0.35.0 machete

| candidate | base right | right | lost | won | change, points | p | same text | tokens per answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| humming_f16 | 95.3% | 95.4% | 0 | 1 | +0.1 ± 0.1 | 1.00 | 92% | 194 |
| humming_fp8 | 95.3% | 95.5% | 10 | 12 | +0.2 ± 0.7 | 0.83 | 29% | 195 |
| humming_int8 | 95.3% | 94.6% | 21 | 12 | -0.7 ± 0.9 | 0.16 | 9% | 187 |

## Recorded calls, greedy; share of calls with the same result as 0.35.0 machete

Tool columns: calls in which either side used a tool. Text column: the other calls. Two rounds, each with a new server start.

| candidate | round | tool calls | same tool % | same arguments % | texts | same text % |
|---|---:|---:|---:|---:|---:|---:|
| humming_f16 | 2 | 129 | 99.2 | 96.9 | 139 | 92.1 |
| humming_fp8 | 1 | – | 92.3 | 67.7 | – | 26.8 |
| humming_fp8 | 2 | 130 | 93.1 | 70.0 | 138 | 28.3 |
| humming_int8 | 1 | – | 93.1 | 61.1 | – | 10.9 |
| humming_int8 | 2 | 131 | 92.4 | 55.0 | 137 | 10.9 |
| humming_f16 | 1 | – | 99.2 | 98.4 | – | 89.2 |

60 labelled questions: the right tool 55 times for all four; of the 40 searches, all filters right 38 (machete, humming_f16, humming_fp8) and 39 (humming_int8).

Machete against itself, another server start: 268 of 268 calls and 1,319 of 1,319 math answers have the same text.

## Low load, 0.15 sessions/s, paired with 0.35.0 machete

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| machete | 148 | 0 | 6.7 | 11.4 | 99 | 0.00 | 0.34 | 2.83 | 59 |
| humming_fp8 | 148 | 0 | 4.3 (**-2.4 ± 1.1**) | 7.6 (**-3.8 ± 1.5**) | 100 (+1 ± 3) | 0.00 | 0.27 (**-0.08 ± 0.01**) | 1.86 (**-0.97 ± 0.21**) | 45 |

## The limit of humming_fp8, each run

| sessions/s | turns | turn p50 s | turn p95 s | within 15 s % | queue s/call | preemptions |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 (again) | 117 / 115 / 128 | 8.4 / 9.0 / 8.7 | 15.7 / 15.7 / 16.5 | 92 / 90 / 91 | 0 / 0 / 0 | 0 / 0 / 0 |
| 0.35 | 111 / 116 / 130 | 20.9 / 8.2 / 38.5 | 41.4 / 14.3 / 62.9 | 25 / 96 / 4 | 2.68 / 0.20 / 9.91 | 20 / 5 / 20 |
| 0.4 | 134 / 114 / 148 | 30.8 / 9.9 / 50.0 | 50.5 / 17.4 / 87.2 | 19 / 88 / 3 | 6.58 / 1.07 / 15.50 | 22 / 5 / 35 |

## Run again in another order, 0.25 sessions/s

| config | within 15 s %, first | again | turn p50 s, first | again |
|---|---:|---:|---:|---:|
| machete | 57 | 59 | 13.4 | 13.3 |
| humming_f16 | 71 | 74 | 12.1 | 11.7 |

Again, humming_f16 against machete: within 15 s +15 ± 20 points, decode per call -0.75 ± 0.37 s.
