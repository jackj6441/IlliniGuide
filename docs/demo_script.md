# Demo script

Status: Implemented. The parts with a language model need ICRN; everything else runs on a laptop or on the public site.

## 1. The application, no GPU (3 minutes)

Use the public site, or start the stack from [deployment.md](deployment.md).

1. Add `ECE 220` under "Courses you've completed" and ask "Can I take ECE 411?" It names exactly what is missing.
2. Ask "What about ECE 391?" to show that a follow-up keeps its context.
3. Open Recommend, choose "Security & privacy", and point out the source links.
4. Ask "What is ECE 999?" to show that it refuses instead of inventing.

Say that this mode uses **no** language model.

## 2. With vLLM on ICRN (3 minutes)

```bash
bash scripts/dev_up.sh
```

This serves Qwen3-14B-AWQ. Before the demo, check that `GET /health` works and that the backend runs with `LLM_BACKEND=vllm_remote`, not `mock`.

1. Ask "Which is better for hardware jobs, ECE 411 or ECE 425?" The agent calls tools first; the answer uses only what they returned.
2. Open the log line `agent_turn` of this request: it lists the milliseconds of every step. The same request id is in the vLLM log.
3. Stop vLLM and ask again. The answer now comes from the rules engine, and its label says so.

If the GPU is not available, say so and show part 3. Never show a mock run as self-hosted inference.

## 3. Serving results (5 minutes, from saved results)

1. [agent_serving.md](agent_serving.md): decode is the bottleneck, so prefix caching alone does not help more; n-gram speculation does.
2. [vllm_upgrade.md](vllm_upgrade.md): the same model made other decisions after an upgrade, and how one switch proved the cause.
3. [router.md](router.md): the hang test. `/health` answers 200 while the engine is stuck.

## 60 seconds

> "I built a serving stack for agent traffic on vLLM, with a real course advisor as the workload. Three results. First, overload: when more students come than one GPU can serve, the router refuses new turns early, and a rules engine answers those. That raised the turns the model answers in time from 25 to 72 percent, and my simulation had predicted 75. Second, hung engines: vLLM's health check stays green when the engine hangs, so the router watches for tokens. On two real replicas it lost two or three requests where the official router lost four or five. Third, I check that faster does not mean worse: vLLM's compact JSON option was fast but broke a third of the answers that had been right, and I traced that to one token. The gain of prefix routing at eight replicas is simulated, and I say so."

If they ask what went wrong, tell the story of [the health checks that stopped](postmortem_router_checks.md).
