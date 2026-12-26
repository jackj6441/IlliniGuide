# Roadmap

**Last reviewed:** 2026-12-24. What exists today, with evidence and limits: [status.md](status.md). The July plan is in the [archive](archive/roadmap_2026-07.md).

## Planned

| Work | Why |
|---|---|
| vLLM 0.35 with FP8 activations in the deployment | 92% of turns in time instead of 28% at 0.3 sessions/s ([linear_kernels.md](linear_kernels.md)). Waits for [PR 68304](https://github.com/vllm-project/vllm/pull/68304) to be released; then a canary |
| Student or advisor ratings of answers | All quality scores so far come from LLM judges |

## Decided against

| Work | Why not |
|---|---|
| A limit per user in the router | The site has no login. A limit per address would hit a whole dormitory or campus network behind one address |

## Not possible with the hardware at hand

Multi-GPU and disaggregated serving, GPU nodes on Kubernetes, and production traffic. They are not claimed anywhere.
