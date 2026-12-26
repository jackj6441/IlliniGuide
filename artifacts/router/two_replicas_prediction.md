# Prefix routing against least-loaded on two real replicas, near capacity: prediction and result

**Result: prefix routing helped.** 45% of turns within 15 s with least-loaded, 53% with prefix: +8.6 ± 3.4 points, better in all 8 pairs. The simulator had said +14 and got the size only roughly: on exactly these arrivals it gives +16, about twice the real gain. Details [at the end](#result).

Everything between here and the result was written on 2026-12-26, before the measurement (in the branch: commits 331bcf7 and dcbd9ab).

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

## Result

2026-12-26, vLLM 0.19.1, Qwen3-4B-AWQ, two engines with 28,624 KV tokens each on one 16 GB slice of an H200, `scripts/router_near_capacity.sh`. No failed turns, no run repeated.

| seed, repeat | least-loaded <= 15 s % | prefix <= 15 s % | difference | p50 s | cached prompt tokens % | the simulator, same arrivals, afterwards |
|---|---:|---:|---:|---|---|---|
| 0, 0 | 58.7 | 65.9 | +7.2 | 13.2 → 12.4 | 70 → 74 | 56 → 67 |
| 0, 1 | 38.0 | 52.7 | +14.7 | 17.5 → 14.7 | 65 → 70 | 34 → 57 |
| 1, 0 | 43.8 | 51.0 | +7.2 | 16.1 → 14.8 | 66 → 69 | 46 → 56 |
| 1, 1 | 45.1 | 53.8 | +8.7 | 15.7 → 14.3 | 67 → 71 | 48 → 61 |
| 2, 0 | 38.5 | 52.3 | +13.8 | 17.4 → 14.3 | 67 → 72 | 38 → 64 |
| 2, 1 | 44.7 | 53.2 | +8.5 | 15.9 → 14.4 | 69 → 73 | 33 → 52 |
| 3, 0 | 27.4 | 29.4 | +2.0 | 23.5 → 20.8 | 63 → 65 | 23 → 37 |
| 3, 1 | 61.1 | 67.5 | +6.4 | 12.8 → 11.9 | 72 → 76 | 62 → 76 |
| **mean** | **44.7** | **53.2** | **+8.6 ± 3.4** | **-1.8 ± 0.8** | 67 → 71 | 43 → 59 (+16 ± 5) |

Against what was fixed in advance:

- **Does prefix routing help on real engines?** Yes: the interval is above 0. The two repeats of a seed share their engines; with one value per seed, 4 instead of 8, it is +8.6 ± 5.2.
- **Was the simulator right about the size?** By the rule above, yes, but barely: +8.6 lies between +8 and +20. That rule was too generous.

**The stricter look, made afterwards:** the simulator with the same seeds. It meets least-loaded well (43 against 45% on average, at most 11 points off in a pair), and the cache hits too (4 points more with prefix, as measured). But it turns them into about twice the gain: +16 instead of +9 points. So its other gains for prefix routing, such as the one for 8 replicas, may be too large as well.

## Why twice as much? Largely the shared GPU

The simulator gave each engine a fixed speed. Measured the same day with `scripts/step_bench.py` on one of the two engines while the other had nothing or 4, 8 or 16 streams to decode (two rounds, within 3% of each other; first round shown):

| the other engine | prefill of 750 tokens, ms | decode per token, 1 stream, ms | 8 streams | 16 streams |
|---|---:|---:|---:|---:|
| idle | 87 | 11.1 | 11.8 | 12.6 |
| 4 streams | 184 | 25.0 | 26.1 | 30.4 |
| 8 streams | 187 | 25.5 | 25.7 | 29.3 |
| 16 streams | 185 | 25.6 | 26.3 | 29.3 |

As soon as the other engine works at all, everything takes 2.1 to 2.4 times as long; how much it works does not matter. So whenever one engine runs dry, the other gets twice as fast: the GPU evens out part of what a better router would have gained.

`router_sim --shared-gpu 2.2` adds this: a step takes 2.2 times as long while the other engine has work. The step times above are too short for agent traffic (guided tool calls, prefill mixed into decoding), so all of them are multiplied by one factor. Same arrivals as the measurement:

| step times multiplied by | least-loaded at 0.4: p50 s | least-loaded at 0.55: <= 15 s % | gain of prefix at 0.55, points |
|---:|---:|---:|---:|
| 1.2 | 8.3 | 71 | +8 ± 3 |
| 1.3 | 9.6 | 55 | +12 ± 2 |
| 1.4 | 10.5 | 39 | +11 ± 3 |
| 1.5 | 11.8 | 26 | +11 ± 6 |
| *measured* | *8.6* | *45* | *+9 ± 3* |

With the shared GPU the gain is +8 to +12 at every speed, instead of +16. Not explained: no single factor meets least-loaded at both loads; real engines lose more speed between 0.4 and 0.55 than simulated ones. For replicas with a GPU each this error should not exist, so it says little about the simulated gain for 8 replicas. That gain is still unconfirmed, because no second GPU was available.
