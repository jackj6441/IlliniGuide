# Refusing new turns under overload, measured on a GPU

2026-12-24. vLLM 0.19.1, Qwen3-14B-AWQ on a 16 GB H200 slice, n-gram speculation, `--max-num-seqs 32`, one replica behind the router. 300 s of arrivals per level, 90 s cut off at each end, 3 repeats with the same arrivals in both runs, client timeout 30 s. `limit10`: `ROUTER_MAX_INFLIGHT=10`. A refused turn counts as not within 15 s. ± is a 95% interval over the 3 paired repeats.

| sessions/s | config | turns | timed out | refused | turn p50 s | turn p95 s | within 15 s % | good turns/min | queue s/call | decode s/call | prompt cached % | KV used max % | preemptions per repeat |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | unlimited | 324 | 0 | 0 | 23.0 | 49.2 | 25 | 14 | 1.70 | 8.26 | 66 | 100 | 14 |
| 0.3 | limit10 | 358 | 0 | 75 | 8.9 (-14.1 ± 5.2) | 16.7 (-32.5 ± 14.2) | 72 (+47 ± 9) | 43 | 0.01 | 3.59 | 76 | 68 | 0 |
| 0.45 | unlimited | 359 | 126 | 0 | 45.2 | 71.6 | 5 | 2.7 | 5.81 | 8.43 | 62 | 100 | 18 |
| 0.45 | limit10 | 424 | 0 | 146 | 10.5 (-34.7 ± 40.7) | 17.7 (-53.9 ± 36.2) | 56 (+51 ± 10) | 39 | 0.00 | 3.54 | 76 | 75 | 0 |

Turns differ between the runs because a session's next turn starts after its last one ends. Percentiles are over answered turns only.

Per repeat, within 15 s: unlimited 0.3: 28.8, 28.6, 18.3; 0.45: 0.8, 0.8, 13.6. limit10 0.3: 73.0, 73.5, 69.2; 0.45: 51.5, 56.4, 60.9.

The simulation, written before this run, gave 26 to 75% at 0.3 and 2 to 53% at 0.45 ([shedding_simulated.md](shedding_simulated.md)).
