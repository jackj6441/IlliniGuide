# Router design, in two pages

Status: Implemented. Measured on two real vLLM replicas that share one GPU slice; everything with more replicas is simulated. No production traffic.

## Problem

An agent turn calls the model two or more times, and every call sends the system prompt, the tool definitions and the whole conversation again. A vLLM server skips the part it still has in its KV cache. With several servers, an ordinary load balancer sends the next call of a conversation to a server that has never seen it, and the prefill starts over.

Three other things go wrong with ordinary balancers:

- A hung engine still answers `/health` with 200, so it keeps getting requests.
- A server that fails *fast* looks idle, so it gets *more* requests.
- When every server is full, each new request makes all of them slower.

## Policy

1. Hash the prompt in blocks of 512 characters, each hash including everything before it.
2. For each replica, remember the blocks that were sent there, least recently used out first.
3. Take the replica with the longest match, unless it has more than 1.05 times its fair share of the requests. Then take the next best.

The memory is a guess about the engine's cache. A wrong guess costs time, never correctness. The guess is good: predicted and real hit rates differ by 1–2 points. The exact alternative is to subscribe to vLLM's KV cache events, which is one more channel to operate.

## When things fail

| What happens | What the router does | Why |
|---|---|---|
| Connection refused | Takes the replica out at once, tries another | Nothing was started, so a retry is free |
| Error before the first byte | Tries one other replica, never more | The request may be what broke the engine: it must not visit all of them |
| Error after the first byte | Passes the error on | The client already has half an answer, and nobody else can continue it |
| Work, but no token for 20 s | Takes the replica out, moves waiting requests, ends open streams with an error | `/health` does not notice a hung engine |
| Three failed requests in a row | Out for 10 s, then it must produce one token before it gets a user again | Health checks that pass must not clear request failures |
| The same request fails on two replicas | Blames the request, not the replicas | Otherwise one client that repeats a bad request takes out every replica |
| Every replica has 10 requests | Answers 429 to *new* agent turns; the app then uses its rules engine | Refusing a later call would throw away work already done |
| The client leaves | Cancels the upstream request, also during prefill | The GPU should not work for nobody |

## Results

| | Real engines | Simulated engines |
|---|---|---|
| Prefix routing against least-loaded, near capacity | 45 → 53% of turns within 15 s, +8.6 ± 3.4 points, 8 of 8 pairs (2 replicas on one GPU) | 62 → 82%, +20 ± 3 points (8 replicas, each with its own GPU) |
| The same at a lower load | No clear difference | |
| Refusing new turns under overload | 25 → 72% of all turns answered by the model in time (1 replica) | 26 → 75%, predicted before the run |
| One of two engines hangs, about 110 turns a run | 2–3 failed turns; official router with a lowered balance threshold 4–5 | 1 of 261 requests failed, in Kubernetes |
| One of two engines dies | 2 and 2; official 2–4 | |

**The simulator promised too much.** I committed its prediction for two real replicas before the run. On the same arrivals it says +16 points where the GPU gave +8.6. The main reason, measured afterwards: two engines on one GPU slow each other down 2.1–2.4 times. With that included it says +8 to +12.

**When it does not help:** under overload, with few replicas, and when prefill is cheap.

**On other people's traffic** (two public traces, prompts of up to 126k tokens, simulated) counting requests is not enough. A second policy counts uncached tokens and carries 12 ± 5% and 5 ± 4% more load, as much as llm-d's default rule. On my own traffic the two are equal.

## What I would use in production

The official vLLM router or llm-d. The official router is written in Rust and needs less than half the CPU per token; one process of mine stops keeping up somewhere between 7,000 and 11,000 tokens/s, and I would plan with 5,000. I would change two things in its setup:

- Lower the balance threshold. The default only acts when two replicas are 64 requests apart, which small deployments never reach.
- Add a liveness probe that **generates a token**. It kept sending requests to a hung engine.

I wrote my own to be able to explain each line of the table above, and most of those lines exist because a review broke an earlier version. The last one is worth its own page: [how one client could stop all health checks](postmortem_router_checks.md).

Details, data and the Chinese notes: [router.md](router.md).
