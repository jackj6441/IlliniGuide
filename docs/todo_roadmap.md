# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Being measured

| Work | Done when |
|---|---|
| Refusing new turns under overload, on the GPU with the app's 30 s timeout | The result is next to the simulation in [router.md](router.md), section 8 |
| Tuned vLLM 0.35.0: default memory fraction, n-gram, 32 sequences | It is at least as fast as tuned 0.19.1, and the upgrade gate passes; then the deployment moves |
| Scheduler plugin on the GPU | The result is next to the prediction in [scheduler_overtaking.md](scheduler_overtaking.md), whatever it is |
| Router failure test with a cold cache, liveness probe on a real engine | Both are in [router.md](router.md) |

## Planned

| Work | Why |
|---|---|
| A limit per user in the router | One noisy client can take all the places that refusing leaves |
| Two router pods in Kubernetes | The app can already choose a fixed pod per conversation (tested with two local processes); the manifests still run one. See [router.md](router.md), section 4 |
| Highest load at which each configuration still meets the 15 s objective | The [cost estimate](agent_serving.md) has it for one configuration only |
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
