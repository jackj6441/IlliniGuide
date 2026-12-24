# Losing a router pod (SIMULATED)

`python -m scripts.router_loss ../artifacts/agent_serving/trace_shape.json`: halfway through ten minutes one router pod dies. The others take over its conversations; a single pod comes back at once with an empty memory. The seconds a real pod needs to start, and what the app does with broken requests, are not simulated.

SIMULATED, 8 engines, sticky entry, 10 arrival sequences, Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0).

| sessions/s each | router pods | requests it was streaming | turns <= 15 s in the next minute, no loss | change with the loss, points |
|---:|---:|---:|---:|---:|
| 0.2 | 1 | 31 | 95% | -0.3 ± 0.6 |
| 0.2 | 2 | 17 | 95% | +0.5 ± 0.6 |
| 0.2 | 3 | 11 | 94% | +0.3 ± 0.5 |
| 0.26 | 1 | 63 | 87% | -0.9 ± 0.8 |
| 0.26 | 2 | 31 | 87% | -0.1 ± 0.8 |
| 0.26 | 3 | 19 | 86% | -0.2 ± 1.2 |
