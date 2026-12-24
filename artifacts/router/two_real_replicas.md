# Two real vLLM replicas behind the router

Two Qwen3-4B-AWQ engines (vLLM 0.19.1, about 28k KV tokens each) on one H200 MIG 1g.18gb slice, 0.4 sessions/s, 3 repeats with the same arrivals, fresh engines for each policy, 2026-12-24.
In brackets: paired difference from least_loaded, mean and 95% interval; bold when it excludes 0.
Made with `scripts/router_matrix.sh`, then `python -m scripts.agent_compare OUT/least_loaded OUT/round_robin OUT/prefix`.

| config | turns | errors | turn p50 s | turn p95 s | SLO points | queue s/call | prefill s/call | decode s/call | prompt cached % | KV tokens used max % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| least_loaded | 235 | 0 | 8.6 | 16.7 | 91 | 0.00 | 0.30 | 3.93 | 73 | 70 |
| round_robin | 230 | 0 | 9.0 (+0.4 ± 1.6) | 18.6 (+1.9 ± 2.4) | 86 (**-5 ± 3**) | 0.00 | 0.34 (**+0.04 ± 0.02**) | 4.31 (**+0.38 ± 0.08**) | 67 | 89 |
| prefix | 237 | 0 | 8.0 (-0.6 ± 0.8) | 16.3 (-0.4 ± 2.9) | 91 (+0 ± 7) | 0.00 | 0.28 (**-0.02 ± 0.01**) | 3.79 (-0.14 ± 0.14) | 76 | 68 |
