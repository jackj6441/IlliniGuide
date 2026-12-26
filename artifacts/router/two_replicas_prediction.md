# Prediction: prefix routing against least-loaded on two real replicas, near capacity

Written on 2026-12-26, **before** the measurement. Status: not measured yet.

The first comparison on two real vLLM replicas ([two_real_replicas.md](two_real_replicas.md)) ran at 0.4 sessions/s, where nothing queued, and found no clear latency difference. The simulator says that this was the wrong load to look at.

## The simulator, adjusted to these engines

`scripts/router_sim.py` with three step times set by hand so that least-loaded matches that first run: 21.3 ms per step (30 for Qwen3-14B), 0.8 ms more per running sequence (0.6), 2,470 prompt tokens/s (2,600). Other combinations would fit three numbers as well. Everything about prefix routing below follows from it; nothing was fitted to the prefix runs.

| 0.4 sessions/s, 3 repeats | p50 s | p95 s | <= 15 s % | prefix against least-loaded |
|---|---:|---:|---:|---|
| measured, least-loaded | 8.6 | 16.7 | 91 | p50 -0.6 ± 0.8 s, +0 ± 7 points |
| simulated, least-loaded | 8.6 | 18.8 | 89 | p50 -0.6 ± 1.3 s, +4 ± 5 points |

## What it predicts at higher load

20 repeats of 240 s for each row, two replicas, 28,000 KV tokens each. Rates are for both replicas together.

| sessions/s | least-loaded <= 15 s % | prefix <= 15 s % | difference, points | difference of p50, s |
|---:|---:|---:|---:|---:|
| 0.45 | 79 | 86 | +7 ± 1 | -1.1 ± 0.2 |
| 0.50 | 71 | 81 | +10 ± 4 | -2.0 ± 0.9 |
| **0.55** | **49** | **63** | **+14 ± 4** | **-3.4 ± 1.1** |
| 0.60 | 44 | 55 | +11 ± 3 | -2.9 ± 1.2 |
| 0.70 | 21 | 29 | +8 ± 2 | -4.4 ± 1.4 |

    python -m scripts.router_sim ../artifacts/agent_serving/trace_shape.json --replicas 2 --rate-per-replica 0.275 --duration 240 --ramp 40 --repeats 20 --kv-tokens 28000 --policies least_loaded,prefix --step-ms 21.3 --seq-ms 0.8 --prefill-tok-s 2470

## The measurement, fixed in advance

- 0.55 sessions/s, 240 s with 40 s left out at both ends, 8 paired repeats: seeds 0 to 3 with 2 repeats each. Fresh engines for each seed and policy; the policy that goes first alternates.
- The number that counts: the paired difference in turns within 15 s.
- **Prefix routing helps on real engines** if the 95% interval of that difference is above 0.
- **The simulator was right about the size** if the measured mean is between +8 and +20 points. That is where the mean of 8 simulated repeats falls about 95% of the time.
- All 8 repeats are published, whatever they say. A run that fails for a technical reason is repeated and mentioned.

What could make it wrong: the two engines share one GPU, so the steps of each get longer when the other is busy too. The simulator takes their speed at 0.4 sessions/s as constant. If they slow down further, both policies are past capacity at 0.55 and the difference shrinks towards the last row.
