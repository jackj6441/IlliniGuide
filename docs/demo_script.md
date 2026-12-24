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

> "IlliniGuide is a course advisor I use as a real workload for LLM serving. The model runs on vLLM on a slice of an H200, calls typed tools for every fact, and falls back to a rules engine. I recorded the agent's calls and replay them against serving configurations with identical arrivals. That showed decode is the bottleneck, and n-gram speculation cut the median turn from 9.9 to 6.7 seconds. The same recording showed that a vLLM upgrade changes which tool the model picks, which no latency dashboard would show. In front of several replicas I wrote a router that follows the prefix cache and notices engines that hang while their health check still passes; its latency gain at eight replicas is from simulation, and I say so."

## Do not claim

The list is at the end of [resume_bullets.md](resume_bullets.md).
