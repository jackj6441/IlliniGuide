# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Being measured

| Work | Done when |
|---|---|
| vLLM 0.35.0 with as much KV cache memory as 0.19.1 | [vllm_upgrade.md](vllm_upgrade.md), section 4, says whether the engine or its memory accounting makes it slower near capacity |
| Router failure test with a cold cache, liveness probe on a real engine | Both are in [router.md](router.md) |

## Planned

| Work | Why |
|---|---|
| A limit per user in the router | One noisy client can take all the places that refusing leaves |
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
