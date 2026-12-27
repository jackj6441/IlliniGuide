# `--stream-interval` on a real vLLM server

vLLM 0.35.0, Qwen3-4B-AWQ, one 16 GB H200 slice, 2026-12-27. Closed loop, short prompts, 256 tokens an answer. `--stream-interval N` puts N tokens in one event. Two server starts for each N; both numbers are shown. The CPU time of vLLM's engine process is left out: it is one full core in every run.

```bash
python -m scripts.stream_interval_bench --model Qwen/Qwen3-4B-AWQ --label every_4 --pid PID_OF_VLLM_SERVE --out out.jsonl
```

| streams | through | N | tokens/s | first token p50, ms | p99, ms | longest silence in an answer, ms | API server, µs/token | router, µs/token | router, cores |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | direct | 1 | 1189 / 1197 | 47 / 47 | 54 / 53 | 22 / 22 | 55.6 / 57.9 | – | – |
| 16 | direct | 4 | 1194 / 1194 | 47 / 47 | 54 / 54 | 66 / 66 | 49.9 / 39.3 | – | – |
| 16 | direct | 16 | 1190 / 1190 | 47 / 47 | 54 / 54 | 230 / 230 | 40.5 / 40.5 | – | – |
| 16 | router | 1 | 1195 / 1195 | 47 / 48 | 54 / 54 | 22 / 22 | 48.5 / 46.1 | 68.0 / 58.7 | 0.08 / 0.07 |
| 16 | router | 4 | 1189 / 1194 | 47 / 47 | 54 / 54 | 67 / 66 | 52.1 / 55.3 | 35.3 / 34.2 | 0.04 / 0.04 |
| 16 | router | 16 | 1195 / 1195 | 47 / 47 | 54 / 54 | 226 / 226 | 29.0 / 29.0 | 17.4 / 13.3 | 0.02 / 0.02 |
| 64 | direct | 1 | 2420 / 2422 | 81 / 80 | 90 / 98 | 38 / 37 | 44.0 / 64.5 | – | – |
| 64 | direct | 4 | 2422 / 2414 | 81 / 82 | 96 / 97 | 122 / 123 | 31.8 / 34.3 | – | – |
| 64 | direct | 16 | 2414 / 2417 | 82 / 83 | 90 / 96 | 443 / 443 | 28.4 / 24.3 | – | – |
| 64 | router | 1 | 2427 / 2414 | 82 / 86 | 93 / 101 | 37 / 38 | 42.7 / 58.0 | 50.6 / 72.0 | 0.12 / 0.17 |
| 64 | router | 4 | 2422 / 2420 | 82 / 81 | 98 / 91 | 118 / 116 | 22.2 / 22.9 | 19.2 / 26.6 | 0.05 / 0.06 |
| 64 | router | 16 | 2412 / 2417 | 84 / 81 | 97 / 90 | 442 / 449 | 30.3 / 21.4 | 14.9 / 15.7 | 0.04 / 0.04 |
| 128 | direct | 1 | 3708 / 3707 | 132 / 136 | 154 / 160 | 63 / 64 | 57.0 / 56.3 | – | – |
| 128 | direct | 4 | 3708 / 3708 | 134 / 136 | 150 / 154 | 186 / 185 | 29.7 / 34.9 | – | – |
| 128 | direct | 16 | 3713 / 3714 | 131 / 134 | 152 / 154 | 694 / 696 | 25.6 / 21.6 | – | – |
| 128 | router | 1 | 3682 / 3687 | 140 / 139 | 167 / 184 | 63 / 65 | 50.2 / 63.1 | 47.9 / 70.9 | 0.18 / 0.26 |
| 128 | router | 4 | 3683 / 3677 | 136 / 136 | 161 / 169 | 198 / 198 | 18.7 / 37.7 | 19.5 / 26.5 | 0.07 / 0.1 |
| 128 | router | 16 | 3709 / 3714 | 134 / 133 | 158 / 159 | 689 / 692 | 24.1 / 14.0 | 12.5 / 18.5 | 0.05 / 0.07 |

Fewer events cost less CPU in the router and in the API server, but neither is the limit here, so tokens per second and the first token stay the same and the text only arrives in larger jumps.
