# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Prepared, waiting for GPU time

| Work | Done when |
|---|---|
| Real engines that hang, die or lose their engine process, behind this router and the official one | [router.md](router.md), section 5 |
| FP8 activations for the INT4 model | [inference report](inference_optimization_report.md) says how much faster prefill gets and whether the answers change |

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
