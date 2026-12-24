# Losing a router pod (SIMULATED)

`python -m scripts.router_loss ../artifacts/agent_serving/trace_shape.json`: halfway through ten minutes one router pod dies. The others take over its conversations; a single pod comes back at once with an empty memory. The seconds a real pod needs to start, and what the app does with broken requests, are not simulated. New turns are refused above 10 requests per engine, shared by the router pods; the others take over the lost pod's part after 10 s. A refused turn counts as not answered.

SIMULATED, 8 engines, sticky entry, limit 10, 10 arrival sequences, Settings(kv_tokens=32368, step_ms=20.0, seq_ms=0.6, prefill_tok_s=2600.0, overtake=0).

| sessions/s each | router pods | requests it was streaming | turns <= 15 s in the next minute, no loss | change with the loss, points | refused in that minute, no loss -> loss |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 1 | 31 | 95% | -0.3 ± 0.6 | 0.0% -> 0.0% |
| 0.2 | 2 | 17 | 95% | -0.2 ± 1.1 | 0.0% -> 0.5% |
| 0.2 | 3 | 11 | 94% | +0.3 ± 0.5 | 0.0% -> 0.0% |
| 0.26 | 1 | 61 | 87% | -0.4 ± 0.7 | 0.6% -> 0.5% |
| 0.26 | 2 | 31 | 87% | -2.8 ± 1.7 | 1.1% -> 5.7% |
| 0.26 | 3 | 19 | 87% | -1.0 ± 1.6 | 0.3% -> 2.2% |
