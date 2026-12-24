# vLLM 0.19.1 against 0.35.0 on recorded agent calls, 2026-12-24

Qwen3-14B-AWQ, H200 MIG 1g.18gb, `--max-model-len 12288 --gpu-memory-utilization 0.93 --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`. Greedy, natural length, 268 calls of the recorded trace, reference: the first run of 0.19.1. Every configuration ran twice.

| Configuration | tool calls | same tool % | same arguments % | texts | same text % | similarity |
|---|---:|---:|---:|---:|---:|---:|
| 0.19.1, second run | 128 | 100.0 | 100.0 | 140 | 100.0 | 1.000 |
| 0.19.1, n-gram speculation | 128 | 100.0 | 100.0 | 140 | 90.0 | 0.988 |
| 0.35.0 | 129 | 75.2 | 45.0 | 139 | 90.6 | 0.976 |
| 0.35.0, only `required` (123 calls) | 123 | 74.0 | 42.3 | – | – | – |
| 0.35.0, only `auto` (135 calls) | 6 | 100.0 | 100.0 | 129 | 89.9 | 0.974 |
| 0.35.0, `VLLM_ENFORCE_STRICT_TOOL_CALLING=0` | 128 | 99.2 | 99.2 | 140 | 90.7 | 0.976 |
| 0.35.0, `--tool-strict-level parameter` | 129 | 75.2 | 48.1 | 139 | 90.6 | 0.976 |

60 labelled first calls (`backend/evaluation/tool_call_cases.v1.json`, a development set):

| Configuration | right tool | all filters right, model | after the application's check | output tokens |
|---|---:|---:|---:|---:|
| 0.19.1 | 55/60 | 33/39 | 37/39 | 3,413 |
| 0.35.0 | 55/60 | 32/40 | 38/40 | 3,455 |
| 0.35.0, old constraint | 55/60 | 33/39 | 37/39 | 3,415 |
| 0.35.0, strict parameters | 55/60 | 33/40 | 38/40 | 3,507 |

Made with `scripts.agent_quality collect` and `compare --trace`, and `scripts.tool_call_eval score`.
