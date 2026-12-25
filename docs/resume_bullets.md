# Resume bullets

Each number has a document behind it. Keep the words "simulated", "slice" and "kind": an interviewer will ask.

## One-page version

If there is room for three:

- Built an open-loop replay benchmark for multi-call agent traffic on vLLM; found decode to be the bottleneck and cut median turn latency 33% (9.9 → 6.7 s) with n-gram speculative decoding on a 16 GB H200 slice.
- Built a vLLM upgrade check that replays recorded agent calls; from 0.19 to 0.35 it found a different tool chosen in 26% of forced calls, traced to a changed output constraint, and 40% less KV cache on a cold start (16 GB slice), about half of it traced to compiler memory counted during profiling.
- Wrote a prefix-aware vLLM router with retries and hung-engine detection; in simulation (8 replicas) turns within 15 s rose from 62% to 82% over least-loaded routing; failover tested on Kubernetes (kind, simulated engines).

For a kernel or performance role, replace the third with the CUDA bullet below. Keep the FP8 bias bug for the interview: it was already fixed upstream.

## LLM serving / ML platform, all

- Built an agent-workload benchmark for vLLM that records multi-call agent turns and replays them as open-loop traffic with paired comparisons; found decode, not prefill, to be the bottleneck and cut median turn latency 33% (9.9 → 6.7 s) with n-gram speculative decoding on a 16 GB H200 slice.
- Wrote a prefix-aware router for vLLM replicas (bounded load, retry before the first byte, stall detection); in simulation with 8 replicas it raised turns within a 15 s target from 62% to 82% over least-loaded routing. Checked the simulated cache hit rates against two real replicas (within 2 points).
- Tested the router on two public production traces (Mooncake, prompts up to 126k tokens) in simulation; found that balancing by request count wastes capacity there, and added a policy that counts uncached tokens: 5–12% more load at the same latency objective (on par with llm-d's default rule), p99 time to first token down 39–50%, no change on the original traffic.
- Built an upgrade gate for vLLM that compares KV cache, errors, latency and the agent's tool choices on recorded calls; comparing 0.19 with 0.35 showed different tool choices in 26% of forced calls, which I traced to a changed output constraint.
- Diagnosed why vLLM 0.35.0 kept 24% less KV cache after a cold start than after a restart on a 16 GB slice: repeated cold and warm starts, then the logs, showed compiler memory counted as activation peak; confirmed it by applying the upstream fix.
- Added overload protection to the router that refuses only new agent turns; on an overloaded GPU, refusing 21% of the turns raised those answered within 15 s from 25% to 72% of all turns, close to the 75% simulated beforehand.
- Added canary rollouts with automatic rollback to the router; simulated rollouts of equally good versions exposed two false alarms, a fixed margin (96% stopped at 3% failures) and windows of different length (up to 100% stopped after a load peak); a binomial test over the same time span stops 2% and 0%, and still stops at least 98% of versions with 10% failures within 500 attempts.
- Tested router and KEDA autoscaling on Kubernetes (kind, simulated engines) with fault injection: an engine that hangs while its health check still passes is taken out in 23 s and restarted automatically, with 1 of 261 requests lost; also fixed a scale-down triggered by lost metrics.
- Traced garbage output of vLLM's online FP8 quantization to layer biases overwritten during weight loading and proved it with a one-condition patch.
- Removed KV-cache preemption at 64 concurrent streams with an FP8 KV cache (2.3× capacity, +32% throughput on Qwen3-8B).
- Wrote a fused SwiGLU + FP8-quantization CUDA kernel and a vLLM graph pass that inserts it: 2.2–2.4× over the separate kernels, 4% less prefill time end to end.

## Agent / AI engineer

- Built a tool-calling course advisor on self-hosted Qwen3-14B with a grounding check and a rules-engine fallback; blind LLM judges scored it 2.71 against 2.44 of 5 for the rules engine on 63 unseen questions.
- Found in recorded agent requests that the model invents search filters which silently hide courses. Prompt changes did not help and a check of the user's own words was right in only 70% of 80 blind cases, so the tool now applies a filter only when the user clearly asked for it and otherwise marks the results, telling the model what it did.

## Be ready for the follow-up

| Bullet | What to say unasked |
|---|---|
| n-gram | 3 paired five-minute repeats at 0.2 sessions/s, −3.2 ± 0.7 s; at 0.3 the slice is overloaded either way; one model, one slice; a 3B model on another workload got slower |
| upgrade gate | the new choices are different, not worse: 55 of 60 labelled questions right in both versions. One model, 123 forced calls. The deployment is still on 0.19.1: this was a study, not a finished rollout. 60 questions show a large loss of quality, not one of a few percent |
| KV cache on the first start | the fix was already merged upstream, hours after the 0.35.0 release; I found the symptom, not the fix. My first two explanations were wrong. It needs a compile peak above the forward peak: upstream saw no loss with default settings on an H100. In Kubernetes a new pod is still cold unless the cache is on a persistent volume or in the image |
| canary | simulated traffic only (five kinds of rollout in kind, run by CI), and the second mistake was found in a review, not by me. With 1% failures in the old version it takes about 47 attempts to stop one with 10%, with 3% about 96. It can't see fast wrong answers; the upgrade gate is for those |
| overload protection | the simulation matched with the limit on; without it, its latencies were 2 to 4 times too high. Refused turns (21%) count as failures and get the weaker answer of the rules engine; one replica, one trace, 3 repeats, ±9 points |
| router | the policy is as good as production-stack's `loadaware` in the same simulation, not better; with n-gram on, as deployed, the gain at that load is 87% → 96%; as capacity at 85% within 15 s it is about a third more sessions (0.21 → 0.28 per second and replica); on two real replicas sharing one GPU, latency was the same as least-loaded within the noise (−0.6 ± 0.8 s); the 8-replica gain is only simulated, and shrinks to +3 points at 4 replicas if prefill is twice as fast. The real pair ran Qwen3-4B at another load; the simulation is fitted to Qwen3-14B |
| public traces | simulated, with an assumed whole H200 that I never had; with prefill twice as fast the extra load is within the noise (4 ± 5%, 2 ± 3%), and past capacity the new policy is worse; settings chosen on one part, reported on five others; llm-d's default weights reach the same capacity (with a worse p99), so it is not a new idea. My first version won on these traces and dropped my own traffic from 96% in time to 0% because it ignored decoding. The deployment still uses the older policy, which is equal on my traffic |
| official vLLM router | compared end to end on 4 simulated engines, 5 paired runs, with an A/A run that differed by at most 1 point. Its defaults did badly on this small, shared-prompt traffic (46% against 95% of turns in time). After one guess at its threshold it was 2 ± 1 points behind at the lower load and 7 ± 3 at the higher, and mine was tuned on this kind of traffic. It kept using a hung engine whose /health passed (11–14 failed turns against 1–4, three runs), without the Kubernetes probe that would restart it. Mine is in Python and one process falls behind above about 5,000 tokens/s; theirs, in Rust, did not at 23,000 |
| FP8 KV | calibration did not matter for speed; time per token rose from 45 to 58 ms |
| online FP8 | already fixed upstream in 0.21.0 when I found it |
| filter check | on the 60 cases I developed with, it looks perfect (5 invented filters → 0); on 80 cases written by someone else it is right in 56. That gap is why the tool shows its decision instead of hiding courses. The recorded requests come from 46 scripted conversations, not real users |

**Not to claim:** production traffic, multi-GPU or disaggregated serving, vLLM on a GPU Kubernetes node, an upstream vLLM contribution.
