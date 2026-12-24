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
| Canary rollout between two engine versions with automatic rollback (in `kind`, simulated engines) | The upgrade study ends where a real rollout begins |
| Runbook with one page per alert, and an error budget for the 15 s target | An alert without an action is noise |
| Cost per 1,000 turns for each configuration | Speed alone does not decide what to deploy |
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
