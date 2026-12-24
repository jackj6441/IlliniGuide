# Agent replay: vLLM configurations on one H200 MIG 1g.18gb slice

Qwen3-14B-AWQ, vLLM 0.19.1, `--max-model-len 12288 --gpu-memory-utilization 0.93`, 2026-12-24.
120 s per run, 20 s ramp, 3 repeats with the same arrivals for every configuration, SLO 15 s per turn.
In brackets: paired difference from fcfs per repeat, mean and 95% interval; bold when it excludes 0.
Made with `scripts/agent_matrix.sh` and `python -m scripts.agent_compare`.

| config | flags | KV cache tokens |
|---|---|---:|
| fcfs | none | 30,304 |
| noasync | `--no-async-scheduling` | 30,304 |
| ngram | `--speculative-config {"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}` | 26,512 |
| ngram_gpu | same with `ngram_gpu` | 26,496 |
| eagle3 | `--speculative-config {"method":"eagle3","model":"AngelSlim/Qwen3-14B_eagle3","num_speculative_tokens":3}` | 15,520 |
| offload | `--kv-offloading-size 12 --disable-hybrid-kv-cache-manager` | 30,304 |
| turn | `--scheduling-policy priority`, earlier turns first | 30,304 |

**0.2 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | acceptance % | external hit % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 104 | 0 | 8.8 | 15.5 | 88 | 0.00 | 0.33 | 4.12 | – | – | – | 53 |
| noasync | 104 | 0 | 8.9 (+0.1 ± 0.2) | 15.8 (+0.2 ± 0.4) | 88 (+0 ± 0) | 0.00 (-0.00 ± 0.00) | 0.30 (**-0.03 ± 0.03**) | 4.20 (**+0.07 ± 0.04**) | 76 | – | – | 53 |
| ngram | 106 | 0 | 6.1 (**-2.7 ± 1.1**) | 11.9 (-3.6 ± 4.1) | 99 (+12 ± 27) | 0.00 (+0.00 ± 0.01) | 0.30 (-0.04 ± 0.04) | 2.71 (**-1.41 ± 0.59**) | 76 | 39 | – | 59 |
| ngram_gpu | 106 | 5 | 6.3 (**-2.5 ± 0.7**) | 11.6 (**-3.9 ± 3.8**) | 94 (+6 ± 34) | 0.00 (-0.00 ± 0.00) | 0.33 (-0.00 ± 0.02) | 2.70 (**-1.42 ± 0.52**) | 76 | 18 | – | 63 |
| eagle3 | 107 | 0 | 5.4 (**-3.4 ± 2.1**) | 10.3 (-5.2 ± 5.7) | 100 (+12 ± 30) | 0.03 (+0.03 ± 0.10) | 0.37 (+0.04 ± 0.04) | 2.25 (**-1.87 ± 0.75**) | 75 | 47 | – | 83 |
| offload | 104 | 0 | 8.8 (+0.0 ± 0.0) | 15.5 (+0.0 ± 0.1) | 88 (+0 ± 0) | 0.00 (+0.00 ± 0.01) | 0.34 (+0.00 ± 0.02) | 4.13 (+0.01 ± 0.03) | 76 | – | 0 | 53 |
| turn | 105 | 0 | 8.8 (-0.0 ± 0.0) | 15.5 (-0.0 ± 0.0) | 88 (+0 ± 1) | 0.00 (-0.00 ± 0.00) | 0.33 (+0.00 ± 0.00) | 4.12 (-0.01 ± 0.02) | 76 | – | – | 53 |

**0.3 sessions/s**

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | acceptance % | external hit % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 157 | 0 | 13.7 | 30.8 | 56 | 0.52 | 0.45 | 6.26 | – | – | – | 98 |
| noasync | 156 | 0 | 14.1 (+0.5 ± 1.9) | 31.7 (+0.9 ± 2.6) | 55 (-0 ± 4) | 0.62 (+0.10 ± 0.56) | 0.38 (-0.07 ± 0.08) | 6.43 (+0.17 ± 0.35) | 72 | – | – | 98 |
| ngram | 163 | 0 | 9.9 (**-3.8 ± 1.9**) | 22.1 (-8.7 ± 10.4) | 76 (**+21 ± 5**) | 0.18 (-0.35 ± 1.02) | 0.37 (-0.08 ± 0.16) | 4.74 (**-1.53 ± 0.77**) | 74 | 38 | – | 99 |
| ngram_gpu | 169 | 14 | 9.9 (**-3.7 ± 2.1**) | 22.2 (-8.6 ± 19.1) | 71 (**+15 ± 14**) | 0.20 (-0.32 ± 1.20) | 0.45 (-0.01 ± 0.23) | 4.64 (**-1.62 ± 1.62**) | 73 | 17 | – | 99 |
| eagle3 | 165 | 0 | 10.3 (**-3.4 ± 3.1**) | 27.9 (-2.8 ± 20.8) | 72 (**+17 ± 12**) | 2.08 (+1.56 ± 1.71) | 0.60 (**+0.15 ± 0.08**) | 3.76 (**-2.51 ± 1.86**) | 67 | 43 | – | 100 |
| offload | 157 | 0 | 13.2 (-0.5 ± 1.8) | 25.8 (-5.0 ± 11.8) | 61 (+5 ± 19) | 0.29 (-0.23 ± 0.54) | 0.38 (-0.07 ± 0.22) | 5.68 (-0.58 ± 1.37) | 77 | – | 13 | 98 |
| turn | 157 | 0 | 13.6 (-0.1 ± 0.4) | 28.1 (-2.7 ± 5.8) | 57 (+2 ± 8) | 0.40 (-0.12 ± 0.38) | 0.42 (-0.03 ± 0.10) | 6.02 (-0.25 ± 0.56) | 74 | – | – | 99 |

**eagle3 against ngram**, paired: 0.2/s turn p50 -0.7 ± 1.4 s, decode -0.46 ± 0.22 s; 0.3/s turn p50 +0.4 ± 4.8 s, queue +1.91 ± 1.45 s.

fcfs has no "prompt cached" value because it ran before that counter was added to the client.

## Checks

Same configuration started again (`fcfs_again` minus `fcfs`): 0.2/s turn p50 +0.0 ± 0.1 s, decode +0.00 ± 0.03 s; 0.3/s turn p50 -0.1 ± 0.4 s, p95 +1.1 ± 3.3 s, SLO +2 ± 8 points, decode +0.08 ± 0.19 s.

Natural output length (`--natural-length`), 0.3/s:

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | acceptance % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fcfs | 156 | 0 | 14.2 | 34.5 | 55 | 0.68 | 0.45 | 6.63 | 73 | – | 99 |
| ngram | 161 | 0 | 9.9 (-4.3 ± 4.7) | 23.4 (**-11.1 ± 10.1**) | 81 (**+26 ± 12**) | 0.26 (-0.42 ± 1.30) | 0.39 (-0.06 ± 0.15) | 5.07 (-1.56 ± 1.85) | 73 | 42 | 97 |
