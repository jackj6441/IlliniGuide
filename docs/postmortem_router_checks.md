# Postmortem: one client could stop all health checks

Found by a code review on 2026-12-27, not by an incident. Reproduced with simulated engines and then with real vLLM, fixed the same day.

## What could happen

1. A user closes the page while an answer is streaming.
2. Later, the replica that served it hangs.
3. The router's health loop crashes, without a visible sign.

From then on nothing was checked. A broken replica stayed in, a recovered one stayed out, and new pods were not found. `/live` still answered 200, so Kubernetes did not restart the router. This is the exact fault the router was written to survive.

The same mistake also leaked memory. Every finished request stayed, with its prompt. Measured on the real router process with stub engines, prompts of recorded sizes, and a third of the clients leaving early:

| Requests | 0 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Before, MB | 60 | 99 | 129 | 158 | 191 | 221 | 251 |
| After, MB | 60 | 81 | 84 | 85 | 85 | 85 | 85 |

The pod's limit is 256 MB, so a router would have been killed after about 12,000 requests, with every open stream on it.

## Why

The router keeps a set of open answers, so that it can end them when their replica hangs. **Nothing ever removed an answer from the set.** When a client left in the middle, its answer stayed there with a timer that had already ended. On the next hang the loop tried to move that timer, Python raised `RuntimeError`, and the loop's task ended. Nobody was waiting for that task, so nobody saw the error.

## On real vLLM

One vLLM 0.35.0 server (Qwen3-4B-AWQ, H200 slice) behind the router. Five clients leave in the middle of an answer. Then the engine process is frozen with `SIGSTOP` while another client reads, and later released. One run for each version ([log](../artifacts/router/health_loop_gpu/README.md)).

| | Before | After |
|---|---|---|
| The client that was reading | Waited for its own timeout, 60 s | Got an error after 20.4 s |
| The engine works again | Still out after 60 s, when I stopped waiting. `/live`: 200 | Back after 12.2 s |

The replica would have stayed out until somebody restarted the router. With a single replica answers went on, because a router whose replicas are all out tries them anyway. With several, the recovered one would never have been used again.

## Why the tests missed it

More than 60 router tests existed, for clients that leave and for engines that hang. Each test had **one** event. The bug needs two, in this order. No test looked at what was left in memory afterwards.

## What changed

| Layer | Change |
|---|---|
| Cause | An answer leaves the set when it ends, however it ends |
| One failed check | It is logged and counted (`router_check_errors_total`, with an alert), and the other replicas are still checked |
| One check that never returns | It is cut off after 10 s |
| The loop itself | `/live` answers 503 after 60 s without a finished round, so Kubernetes restarts the pod |
| Tests | The sequence above, and a mixed run: 250 clients that stay or leave at random times while three engines hang, break, refuse and recover. At the end every counter is zero and no answer is left in memory |

Undoing the first change makes the mixed run fail. Undoing it together with the timer guard makes both tests fail.

## A second one, in the application

The router ends a cut-off stream with an error event. The application ignored that event, so a student saw half an answer marked as complete, and the circuit breaker counted a success. Now an error in the stream, or a stream that stops without its end marker, counts as a failure, and the page says that the answer was cut off.

## Looking for more of the same kind

After the fix, a second review searched only for sequences of two events. It reproduced five more, all fixed:

| Sequence | What went wrong | Fix |
|---|---|---|
| One replica is lost while it streams three answers | The application's circuit breaker counted three failures and stopped using the model for 15 s, although the other replica worked | Calls that overlap and fail within 3 s are one incident |
| A replica hangs, then its pod leaves DNS | It was no longer checked, so its open streams never ended | Replicas that still have requests are checked until they are done |
| A health check is sent, the replica fails three requests and is taken out, then the old check is answered with 200 | It came back at once, without the token test | An answer that is older than the ejection is ignored |
| The canary is removed, and a stable pod gets its old address | The pod counted as canary; as the only stable pod it got no traffic at all | An address in the stable list is stable |
| The breaker's test request works, and the user closes the page | The breaker stayed open for another 15 s | A stream that had begun counts as an answer |

For the first one I did not take the proposed fix, which counted only calls that began after the last failure. With a hung engine and a 30 s timeout the breaker would have needed 90 s to open.

## Lessons

- A background task needs an owner. If its death is silent, the liveness probe has to notice it.
- Test sequences of faults, and check what is left afterwards, not only the answers.
- I had tested each side of the router's error message. I had not tested that the application understands it.
