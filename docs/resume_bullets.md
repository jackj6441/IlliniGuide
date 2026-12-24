# Resume bullets

Each number has a document behind it. Keep the words "simulated", "slice" and "kind": an interviewer will ask.

## LLM serving / ML platform

- Built an agent-workload benchmark for vLLM that records multi-call agent turns and replays them as open-loop traffic with paired comparisons; found decode, not prefill, to be the bottleneck and cut median turn latency 31% (8.8 → 6.1 s) with n-gram speculative decoding on a 16 GB H200 slice.
- Wrote a prefix-aware router for vLLM replicas (bounded load, retry before the first byte, stall detection); in simulation with 8 replicas it raised turns within a 15 s target from 62% to 82% over least-loaded routing. Checked the simulated cache hit rates against two real replicas (within 2 points).
- Built an upgrade gate that replays recorded agent calls against two vLLM versions; before a 0.19 → 0.35 upgrade it caught 43% less KV cache and different tool choices in 26% of forced calls, which I traced to a changed output constraint.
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
| n-gram | 3 paired repeats, −2.7 ± 1.1 s; one model, one slice; a 3B model on another workload got slower |
| upgrade gate | the new choices are different, not worse: 55 of 60 labelled questions right in both versions. One model, 123 forced calls |
| router | on two real replicas sharing one GPU, latency was the same as least-loaded within the noise (−0.6 ± 0.8 s); the 8-replica gain is only simulated, and shrinks to +3 points at 4 replicas if prefill is twice as fast |
| FP8 KV | calibration did not matter for speed; time per token rose from 45 to 58 ms |
| online FP8 | already fixed upstream in 0.21.0 when I found it |
| filter check | on the 60 cases I developed with, it looks perfect (5 invented filters → 0); on 80 cases written by someone else it is right in 56. That gap is why the tool shows its decision instead of hiding courses. The recorded requests come from 46 scripted conversations, not real users |

**Not to claim:** production traffic, multi-GPU or disaggregated serving, vLLM on a GPU Kubernetes node, an upstream vLLM contribution.
