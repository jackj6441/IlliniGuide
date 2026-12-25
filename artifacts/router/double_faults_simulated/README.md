# Two faults at once (SIMULATED engines)

Written by a reviewer (a language model) who was asked to break the router; it found two bugs. Real router over
HTTP, limit of 10 requests per replica, `prefix`, recorded turns; clients behave like the app (30 s timeout,
three tries after a 5xx). One run of 120 s each. "Before" is commit e987937.

| scenario | | most in flight | in time, 30–60 s | in time, 60–90 s |
|---|---|---:|---:|---:|
| 5 turns/s; one replica dead, the good one answers 500 for 8 s | before | 70 | 0 | 0 |
| | after | 11 | 28 | 29 |
| the same, but the first replica always answers 500 | before | 72 | 0 | 0 |
| | after | 11 | 31 | 32 |

A request that every engine answers with 500, one every 5 s, two good replicas, 1.5 turns/s: before, the replicas
took traffic for 30 and 74 of 120 s and 20 turns were refused; after, 120 and 120 s and 1 turn.

Reproduce, from `backend/`:
`PYTHONPATH=. .venv/bin/python ../artifacts/router/double_faults_simulated/double_faults.py '{"kinds":["dead","ok"],"rate":5,"dur":120,"bursts":[[30,8,[1]]]}' 19800`
