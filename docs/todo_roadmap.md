# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Being measured

| Work | Done when |
|---|---|
| Steady-state replays (5 minutes instead of 2) of the serving configurations | The headline numbers hold, or the documents are changed |
| Tuned vLLM 0.35.0: default memory fraction, n-gram, 32 sequences | It is at least as fast as tuned 0.19.1, and the upgrade gate passes; then the deployment moves |
| Scheduler plugin on the GPU | The result is next to the prediction in [scheduler_overtaking.md](scheduler_overtaking.md), whatever it is |
| Router failure test with a cold cache, liveness probe on a real engine | Both are in [router.md](router.md) |

## Planned

| Work | Why |
|---|---|
| Highest load at which each configuration still meets the 15 s objective | The [cost estimate](agent_serving.md) has it for one configuration only |
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
