# Steady-state replays

vLLM 0.19.1, Qwen3-14B-AWQ, 16 GB slice of an H200 (`--max-model-len 12288 --gpu-memory-utilization 0.93`). `ngram_seqs32` adds `--max-num-seqs 32`. Sessions arrive for 300 s; the first and last 90 s are left out; 3 repeats, one server start per configuration. In parentheses: the change from fcfs within the same arrivals, mean ± 95% interval; bold when it excludes zero.

**0.2 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 180 | 0 | 9.9 | 18.7 | 85 | 0.00 | 0.35 | 4.52 | 73 |
| ngram | 183 | 0 | 6.7 (**-3.2 ± 0.7**) | 12.1 (**-6.6 ± 3.4**) | 99 (**+14 ± 11**) | 0.00 (+0.00 ± 0.01) | 0.30 (**-0.05 ± 0.02**) | 2.94 (**-1.58 ± 0.28**) | 68 |
| ngram_seqs32 | 181 | 0 | 6.7 (**-3.2 ± 1.2**) | 12.1 (**-6.6 ± 3.2**) | 99 (**+14 ± 12**) | 0.00 (+0.00 ± 0.01) | 0.30 (**-0.05 ± 0.03**) | 2.94 (**-1.58 ± 0.28**) | 56 |

**0.25 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 276 | 0 | 15.0 | 31.3 | 49 | 0.65 | 0.45 | 6.74 | 100 |
| ngram | 282 | 0 | 11.4 (**-3.6 ± 3.1**) | 24.9 (-6.5 ± 14.4) | 71 (+22 ± 28) | 0.45 (-0.20 ± 1.13) | 0.40 (-0.05 ± 0.11) | 4.96 (**-1.79 ± 0.83**) | 100 |
| ngram_seqs32 | 281 | 0 | 11.0 (**-4.0 ± 2.4**) | 20.5 (**-10.8 ± 7.3**) | 77 (**+28 ± 15**) | 0.03 (-0.62 ± 2.56) | 0.35 (-0.09 ± 0.17) | 4.59 (**-2.16 ± 0.81**) | 95 |

**0.3 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 296 | 0 | 35.8 | 77.5 | 7 | 7.01 | 0.70 | 9.34 | 100 |
| ngram | 301 | 0 | 29.9 (-5.8 ± 7.3) | 65.9 (-11.6 ± 17.6) | 16 (+8 ± 22) | 5.29 (-1.72 ± 3.28) | 0.58 (**-0.12 ± 0.06**) | 7.64 (**-1.70 ± 0.46**) | 100 |
| ngram_seqs32 | 325 | 0 | 22.5 (**-13.3 ± 9.0**) | 46.7 (**-30.8 ± 6.2**) | 28 (**+21 ± 2**) | 1.50 (**-5.50 ± 3.03**) | 0.54 (**-0.16 ± 0.02**) | 8.11 (**-1.23 ± 0.67**) | 100 |

## Only the turns that both runs measured (arrived 90 to 390 s)

| sessions/s | config vs fcfs | turns in both (of base / of config) | turn p50 s | change | SLO % | change |
|---:|---|---:|---:|---:|---:|---:|
| 0.2 | ngram | 303 (307 / 306) | 10.0 → 6.7 | **-3.2 ± 1.1** | 84 → 99 | **+14 ± 10** |
| 0.25 | ngram | 445 (451 / 459) | 16.5 → 12.0 | -4.5 ± 4.6 | 45 → 67 | **+22 ± 12** |
| 0.3 | ngram | 472 (477 / 493) | 41.8 → 34.4 | -7.4 ± 7.8 | 4 → 10 | +6 ± 15 |
| 0.2 | ngram_seqs32 | 303 (307 / 306) | 10.0 → 6.7 | **-3.3 ± 1.1** | 84 → 99 | **+14 ± 10** |
| 0.25 | ngram_seqs32 | 445 (451 / 469) | 16.5 → 10.9 | **-5.7 ± 5.3** | 45 → 76 | **+31 ± 14** |
| 0.3 | ngram_seqs32 | 472 (477 / 521) | 41.8 → 24.9 | **-16.9 ± 4.3** | 4 → 22 | **+18 ± 8** |

What `--max-num-seqs 32` adds to n-gram (KV cache 26,512 -> 32,368 tokens):

| sessions/s | config vs ngram | turns in both (of base / of config) | turn p50 s | change | SLO % | change |
|---:|---|---:|---:|---:|---:|---:|
| 0.2 | ngram_seqs32 | 306 (306 / 306) | 6.7 → 6.7 | -0.1 ± 0.2 | 99 → 99 | +0 ± 0 |
| 0.25 | ngram_seqs32 | 458 (459 / 469) | 12.0 → 10.9 | -1.2 ± 1.4 | 66 → 75 | **+9 ± 4** |
| 0.3 | ngram_seqs32 | 493 (493 / 521) | 34.2 → 24.9 | -9.3 ± 10.6 | 10 → 22 | **+12 ± 5** |

## EAGLE-3 with `--max-num-seqs 32`

2026-12-24, 0.19.1, three draft tokens, `AngelSlim/Qwen3-14B_eagle3`; same arrivals. KV cache 15,520 tokens against 32,368 for n-gram. In brackets: paired difference from n-gram with `--max-num-seqs 32`.

| sessions/s | turns | p50 s | p95 s | within 15 s % | queue s/call | prefill s/call | decode s/call | acceptance % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 184 | 5.9 (**-0.8 ± 0.6**) | 12.0 (-0.1 ± 2.8) | 98 (-1 ± 4) | 0.05 (+0.05 ± 0.10) | 0.40 (**+0.10 ± 0.05**) | 2.59 (**-0.35 ± 0.05**) | 44 |
| 0.25 | 248 | 20.6 (+9.5 ± 15.2) | 42.6 (+22.2 ± 24.0) | 33 (-44 ± 48) | 5.89 (+5.85 ± 7.00) | 0.73 (**+0.38 ± 0.19**) | 4.29 (-0.30 ± 0.92) | 44 |
| 0.3 | 283 | 42.7 (**+20.1 ± 11.0**) | 91.8 (**+45.1 ± 19.3**) | 3 (**-25 ± 6**) | 13.12 (**+11.62 ± 5.72**) | 0.78 (**+0.24 ± 0.04**) | 4.67 (**-3.44 ± 0.76**) | 44 |
