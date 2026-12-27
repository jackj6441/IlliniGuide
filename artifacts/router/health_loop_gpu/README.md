# The health loop on real vLLM, before and after the fix

2026-12-27, vLLM 0.35.0, Qwen3-4B-AWQ, one 16 GB H200 slice, one replica behind the router, one run for each version. The application's own client sends everything through the router.

1. 100 whole answers.
2. Five clients leave after 20 tokens.
3. One client reads a long answer. After 2 s the engine process gets `SIGSTOP`.
4. When that client is done, the engine gets `SIGCONT`. Wait for up to 60 s until the router's `/health` is 200.

| | before (`7ca669d`) | after (`4285b5a`) |
|---|---|---|
| Step 1, `router_requests_total{status="200"}` | 100 | 100 |
| Step 3, the client | 175 deltas, then `ReadTimeout` after 60.1 s | 175 deltas, then `VLLMServerError: the model server stopped answering` after 20.4 s |
| Step 4, `/health` | 503 for the whole 60.4 s | 200 after 12.2 s |
| `/live` at the end | 200 | 200 |
| `router_check_errors_total` | does not exist | 0 |

In the old version requests still reached the engine after step 4, because a router whose replicas are all out tries them anyway. With a second replica the recovered one would have stayed unused.
