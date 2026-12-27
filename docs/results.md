# Results

Every result, including the ones that did not work. One 16 GB slice of an NVIDIA H200, unless marked as simulated. A *turn* is one student question, usually two or more LLM calls; the target is 15 s. Most ± are 95% intervals of paired runs with the same arrivals.

## Measured on the GPU

vLLM 0.19.1 on the slice, unless a row says otherwise.

| Question | Result | Details |
|---|---|---|
| Which vLLM settings help agent traffic? | N-gram speculative decoding cut the median turn from 9.9 to 6.7 s; turns within 15 s rose from 85% to 99% | [agent_serving.md](agent_serving.md) |
| What if more students come than one replica can serve? | Refusing 21% of the turns, which then get the rules engine, lets the model answer 72% of all turns within 15 s instead of 25%; a simulation had predicted 75% | [router.md](router.md) |
| Can the same model run faster on this GPU? | Yes, with FP8 inputs on vLLM 0.35.0: 28% → 92% of turns in time at 0.3 sessions/s. At 0.15 both are in time; at 0.35 it breaks down too. No loss found on 1,319 math questions, and none that matters in course advice: −0.05 of 5 points (−0.16 to +0.06, blind LLM judges). It chooses another tool in 7–8% of recorded calls | [linear_kernels.md](linear_kernels.md) |
| Is vLLM 0.35.0 safe to deploy as it is? | No. Near capacity it answers 33 ± 32 points fewer turns in time with default settings, which keep 21–40% less KV cache. With the same KV cache it is still 18 ± 14 points fewer. It also chooses another tool in 26% of forced tool calls | [vllm_upgrade.md](vllm_upgrade.md) |
| What if the KV cache is full? | Storing it in 8 bits gave 32% more throughput at 64 streams (Qwen3-8B). That load is past the latency target either way: for the target the limit is 8 streams | [inference report](inference_optimization_report.md) |
| What do users notice when a replica hangs? | Of about 110 turns per run, the router here loses 2–3, the official one 4–5: it watches for tokens, not `/health`. A later version that also ends the cut-off answers lost 1–2, in runs made afterwards. The official router ran with a lowered balance threshold. When a replica dies outright, both lose 2–4 (two real vLLM replicas on one GPU, 2–3 runs each) | [router.md](router.md) |
| Does routing by prefix cache help real engines? | Yes, near capacity: 45% → 53% of turns in time, better in 8 of 8 pairs (Qwen3-4B, two replicas on one GPU). At a lower load there was no clear difference. The simulator overstated the gain about twofold. Main reason, measured: on a shared GPU an engine is 2.1–2.4× slower while the other works | [prediction and result](../artifacts/router/two_replicas_prediction.md) |
| Does the canary judge real vLLM versions correctly? | Mostly. It passed 0.35.0 in 4 of 4 runs and stopped a slow setup in 2 of 2. It missed a vLLM bug that fails 1% of the calls in 3 of 4 runs, one of them after I improved the rule. Errors that rare need about 1,000 requests to the new version, not 300: a longer run caught it, after saying "passed" for a moment | [results](../artifacts/router/real_canary.md) |
| Can the JSON grammar itself speed up decoding? | Yes, as a speculative draft: with the white space fixed too, a schema-constrained call takes 0.39 instead of 0.83 s, with 77 of 80 labelled answers right either way. vLLM's own switch for fixed white space got only 49 right. The median forced tool call is 13–14% faster. Agent answers gain 3% in tokens/s at 8 streams and nothing in latency (vLLM 0.35.0, not deployed; the idea is SGLang's) | [grammar_draft.md](grammar_draft.md) |
| Can a custom CUDA kernel help? | 2.2–2.4× faster than the two kernels it fuses, but only 4% of prefill time | [fused_ops.md](fused_ops.md) |

## Simulated

Real router code, engines that follow vLLM's scheduler step by step. For the engine without n-gram speculation, step times fitted to one GPU replay were checked against nine others. The n-gram engine, used for the first router result below, was fitted to all nine of its replays, so that shows a fit; its later prediction for overload held (75% predicted, 72% measured).

| Question | Result | Details |
|---|---|---|
| Which replica should get a request? | With 8 replicas, prefix routing carries about a third more sessions than least-loaded, with 85% of turns in time. Not confirmed on 8 GPUs. For two replicas on one GPU the simulator overstated the gain about twofold | [router.md](router.md) ([reproduce it](router.md#reproduce)) |
| Does that hold on other people's traffic? | Only partly. On two public traces with prompts of up to 126k tokens, counting uncached tokens instead of requests carries 12% and 5% more load, the same as llm-d's default rule. The GPU here is a whole H200, assumed and not measured; with twice its prefill speed the gain disappears in the noise | [results](../artifacts/router/public_traces_simulated/README.md) |
| What if an engine hangs but its health check passes? | Taken out after 23 s, its pod restarted after about 2.5 minutes, 1 of 261 requests lost (one run, Kubernetes in `kind`) | [router.md](router.md) |
| Is the official vLLM router better? | For production, yes. With its default threshold only 46% of turns finish within 15 s here, against 95% for mine; with a lower one it is 2–7 points behind a router tuned for this traffic. It is in Rust and never fell behind at 23,000 tokens/s, where one process of mine stops at about 5,000. Add a liveness probe that generates a token: it kept using a hung engine, also with real vLLM | [router.md](router.md) |
| When does a rollout stop by itself? | A new version that fails 10% of its requests is stopped after about 48 of them (old version: 1%; the new one gets 5% of the traffic). An equally good one is stopped in 0–1% of simulated rollouts | [router.md](router.md) |
| What if two things fail at once? | Three bugs that every test had missed, for example: one dead replica switched the overload limit off for the other. All fixed | [results](../artifacts/router/double_faults_simulated/README.md) |
