# One of two real vLLM replicas breaks under load

`scripts/router_failures.sh`, 2026-12-25/26: two vLLM 0.19.1 servers (Qwen3-4B-AWQ) on one 16 GB slice of an H200, 0.3 sessions/s for 150 s, one replica broken at 40 s for 60 s. Table: `python -m scripts.router_failures`.

`official` is `vllm-router` with a lowered balance threshold. `ours` is this router before pull request 31, `ended` after it (it ends the streams of a hung replica). `?`: that router does not name its healthy replicas. "Turns hit" arrived or ran from the failure to 60 s after it; a failed turn counts as endless. "never": the replica did not come back, its restart failed.

| failure | router | runs | turns | failed turns, by run | taken out after s | used again after s | turns hit | hit: p50 s | hit: p95 s | hit: <= 15 s % |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| engine | official | 2 | 237 | 3, 2 | ?, ? | ?, ? | 147 | 3.4 | 9.6 | 97 |
| engine | ours | 2 | 237 | 2, 2 | 1, 1 | 138, 129 | 147 | 3.4 | 8.7 | 97 |
| hang | ended | 3 | 339 | 2, 1, 2 | 22, 22, 22 | 60, 61, 60 | 210 | 4.2 | 17.8 | 94 |
| hang | official | 3 | 336 | 5, 5, 4 | ?, ?, ? | ?, ?, ? | 207 | 4.2 | inf | 86 |
| hang | ours | 3 | 339 | 2, 3, 2 | 22, 20, 22 | 60, 62, 60 | 211 | 4.2 | 20.6 | 94 |
| kill | official | 3 | 346 | 2, 3, 4 | ?, ?, ? | ?, ?, ? | 215 | 3.8 | 10.1 | 96 |
| kill | ours | 2 | 233 | 2, 2 | 2, 1 | never, 75 | 146 | 3.9 | 10.1 | 97 |

Seconds until a failed turn of a hang ended: official 30.0–42.7, ours 30.8–39.0, ended 22.2–31.3.

`ended` ran after the other two, not in turn with them. A run in which the broken replica failed to restart three times was repeated (official, kill, 4 failed turns); the repeat ended the same way (3 failed turns) and is the one shown. The third runs of `engine` for both and of `kill` for ours are missing: two engines on one slice often failed to start, with an internal error of PyTorch about memory.
