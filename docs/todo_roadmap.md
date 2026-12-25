# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Prepared, waiting for GPU time

| Work | Done when |
|---|---|
| vLLM 0.35.0 with as much KV cache memory as 0.19.1 | [vllm_upgrade.md](vllm_upgrade.md), section 4, says whether the engine or its memory accounting makes it slower near capacity |
| Router failure test with a cold cache, liveness probe on a real engine | Both are in [router.md](router.md) |

## Planned

| Work | Why |
|---|---|
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Decided against

| Work | Why not |
|---|---|
| A limit per user in the router | The site has no login. A limit per address would hit a whole dormitory or campus network behind one address |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
