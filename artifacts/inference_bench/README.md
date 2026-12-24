# Inference benchmark artifacts

Measured on ICRN, H200 NVL MIG 1g.18gb slice (16 GiB, 16 SMs), vLLM 0.19.1, 2026-12-12.
Written up in `docs/inference_optimization_report.md`.

| path | contents |
|---|---|
| `REPORT.md` | every configuration × concurrency level, from `backend/scripts/summarize_inference_bench.py`, plus the SLO-safe concurrency recommendation per run |
| `<label>/table.md` | per-level table written by `vllm_bench.py` |
| `<label>/server_facts.txt` | flags, versions and vLLM's own capacity lines (weights GiB, KV GiB, KV tokens) |
| `quality/<candidate>.vs.<reference>.json` | quality-gate scores from `quality_probe.py compare` (50 greedy RAG answers) |
| `fp8_online_root_cause/results.jsonl` | output of `backend/scripts/fp8_online_repro.py`: quantizer check per layer, then biases and text with and without the fix |
| `diagnose/<label>.jsonl` | 4-answer checks from `scripts/quick_answer_check.sh` used to bisect the FP8 bug |

**Rejected configurations.** `q3b-fp8w`, `q3b-fp8w-fp8kv`, `q3b-fp8w-maxseqs16`, `q3b-fp8w-maxseqs256` and `q7b-fp8w` used vLLM's online `--quantization fp8`. That path produced garbage text (see `quality/*fp8w*.json` and `diagnose/fp8-*.jsonl`). Their timings are real, but they are not deliverable configurations. The quality-gated FP8 runs are the `*fp8block*` ones.

**Not in the repo.** The raw `summary.json`, per-request `requests.jsonl`, full `server.log` files, the 50-answer quality JSONL files and `rag_workload.jsonl` stay on the ICRN machine (`~/IlliniGuide/artifacts/inference_bench/`). All of them can be regenerated with the commands in the report's §10.
