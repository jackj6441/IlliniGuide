# Runbook

What to do when an alert fires. The serving alerts are in `infra/k8s-vllm/base/alerts.yml`, the two for the 15 s objective in `infra/prometheus/slo.yml`. Nobody is on call for this project and no Alertmanager is configured: the alerts are visible in Prometheus only. The steps for a hung replica, a killed pod and lost metrics were practised in `kind` with simulated engines; the others were not.

**The objective.** 90% of agent turns give an LLM answer within 15 s, over 30 days. A fast fallback to the rules engine still counts as bad.

Set this once:

```bash
alias k="kubectl -n vllm"
```

## AgentSLOFastBurn

More than half of the turns are bad now. Students still get answers from the rules engine, so there is time to look first.

1. **Slow or failing?** In Prometheus: `sum by (outcome) (rate(illiniguideserve_agent_turns_total[5m]))`. Mostly `error`: vLLM or the router is unreachable, go to [VLLMNoReplica](#vllmnoreplica). Mostly `rejected`: answers fail the grounding check; ask what changed in the model, the prompt or the vLLM version ([vllm_upgrade.md](vllm_upgrade.md)).
2. **Slow:** look at one `agent_turn` log line. It lists the milliseconds of every step. Large `llm_ms`: go to [VLLMQueueing](#vllmqueueing). Large `tool_ms`: the database.
3. **To stop the burn:** set `LLM_BACKEND=evidence_only` and restart the backend. All answers then come from the rules engine.

## AgentSLOSlowBurn

More than a fifth of the turns are bad for hours. Usually the load has grown past what the replicas can hold: one 16 GB slice as deployed gives 99% within 15 s at 0.2 new conversations per second, 77% at 0.25 and 28% at 0.3 ([steady.md](../artifacts/agent_serving/steady.md)). Without n-gram it is 85% at 0.2: check that the flag is still there. Then add a replica. Many `refused` turns: see [RouterShedding](#routershedding). Not urgent.

## VLLMNoReplica

No engine answers.

1. `k get pods -l app=vllm` and `k describe pod POD`. `Pending`: no free GPU. `CrashLoopBackOff`: read `k logs POD --previous`.
2. "No available memory for the cache blocks" after an upgrade: the new version counts more in the memory budget. Raise `--gpu-memory-utilization` or lower `--max-model-len`.
3. After a bad rollout: `k rollout undo deploy/vllm`.

Loading takes minutes. Watch the startup probe, don't delete pods that are loading.

## VLLMQueueing

Requests have waited for two minutes.

1. `k get hpa`: at its maximum? Then the cluster is too small: raise `maxReplicaCount` in `autoscale.yaml` if there are GPUs.
2. Below the maximum: is a new pod `Pending` or loading? Then wait.
3. Queue but low KV usage (`vllm:kv_cache_usage_perc`): the limit is `--max-num-seqs`, not memory.
4. One replica waits and the others are idle: compare `router_inflight` per replica.

## VLLMPreempting

The KV cache is full and vLLM throws work away and repeats it. More concurrency makes it worse.

1. Compare "GPU KV cache size" in the startup log with the last deployment. Smaller: something in the flags or the version changed.
2. Lower `--max-num-seqs`, so that requests wait instead of being thrown away, or add a replica.
3. For later: an FP8 KV cache holds 2.3 times the tokens ([inference report](inference_optimization_report.md)).

## RouterRetries

Replicas fail requests before the first token.

1. `sum by (replica, status) (rate(router_requests_total[5m]))` shows which replica, and `error` (connection) or a 5xx status.
2. One replica: read its log, then delete the pod. The router stops using it by itself after 3 failures.
3. All replicas: probably a request they all refuse. The request id in the router log is also in the vLLM log.

## RouterShedding

Every replica has `ROUTER_MAX_INFLIGHT` requests, so the router answers new agent turns with 429 and the app uses its rules engine. This protects the turns that already run; it is not a fault by itself.

1. `k get hpa` and `k get pods`: is a new replica loading? Then it ends by itself.
2. At the maximum: add GPUs and raise `maxReplicaCount`. If there are none, leave it. Raising the limit only turns fast refusals into slow answers for everybody ([router.md](router.md)).
3. One replica down or stalled makes the others full: check `router_replica_up`.

## VLLMStalled

A replica had work and made no token for 20 s, while `/health` said 200. **The router has already taken it out**, and the liveness probe should restart it within 3 minutes.

1. `k get pods -l app=vllm`: did the restart count go up? Then only look for the cause: `k logs POD --previous`.
2. Not restarted after 5 minutes: `k exec POD -- python3 /probe/liveness.py; echo $?`. Save a stack trace first if you can (`py-spy dump`), then `k delete pod POD`.
3. The same replica again and again: a bad GPU or a request that hangs the engine. Compare the last request ids in the router log.

The alert stays on for 10 minutes after the event.

## RouterCheckErrors

A bug in the router, not a broken replica: the check of one replica raised an unexpected error. Requests still flow and the other replicas are still checked, but **this replica may never be taken out or let back in**.

1. `k logs deploy/vllm-router | grep -A30 "the check of"`: the log has the replica and the stack trace.
2. If the replica is wrongly out (`router_replica_up` is 0 and it answers), restart the router: `k rollout restart deploy/vllm-router`.
3. If the checks stop altogether, `/live` answers 503 after 60 s and Kubernetes restarts the pod by itself. Background: [postmortem](postmortem_router_checks.md).

## CanaryNotServing

The new version gets a share of the turns but has no ready pod, so the old version answers them. Students notice nothing, but **the new version is not being tested**.

1. `k get pods -l app=vllm-canary`: `CrashLoopBackOff` or not ready? Read `k logs deploy/vllm-canary --previous`.
2. `Pending`: no free GPU node.
3. Give up for now: `k scale deploy/vllm-canary --replicas=0` and set `ROUTER_CANARY_SHARE` to 0, or the alert stays.

Go on with a rollout only when `router_canary_passed` is 1, on every router pod. **Choose the number of attempts before you start** and look then: whoever stops at the first "passed" lets more bad versions through than the numbers here say. It needs 300 attempts without a rollback and without clearly more failures than the old version, and a later failure can take it back. How sure that is depends on the attempts. In simulation with 5% of the traffic, of versions that fail 3% instead of 1%, 25% counted as passed after 300 attempts and none after 1,000; of 1.3% instead of 0%, 10% and none. Wait for 1,000 when rare errors matter: on real vLLM a bug that fails 1.5% of the calls read "passed" at 300, and "doubtful" from about 350 on.

## CanaryDoubtful

Over the whole rollout the new version fails more often than the old one (an equally good version looks like this in about 5% of the rollouts at any one moment, and in about 13% at some moment within 1,000 attempts), but too rarely to be stopped. It keeps its share, so a few students still meet the errors. **Don't go on with the rollout.**

1. Read what fails: `k logs -l app=vllm-canary --tail=-1 | grep -i error`. Errors that the old version's log never shows are a bug of the new one, however rare. A real vLLM failed about 1% of its calls this way ([the runs](../artifacts/router/real_canary.md)).
2. A bug: `k scale deploy/vllm-canary --replicas=0`, set `ROUTER_CANARY_SHARE` to 0.
3. Several router pods: each judges only its own requests, so four pods can all say "passed" after one failure each. Take `sum by (version) (router_canary_failures)` and the same for `router_canary_attempts`, and in `backend/` run `python -c "from router.canary import chance_if_equal as c; print(c(NEW_FAILED, NEW, OLD_FAILED, OLD))"`. Below 0.05 is doubtful.
4. The old version had an outage during the rollout: its failures count forever and can hide a bug of the new one. Restart the router and count again.
5. The same errors on both versions: wait. With more attempts the doubt goes away by itself if the versions are equally good.

## CanaryRolledBack

The new version gets no more traffic; students are served by the old one. **Nothing is urgent, but don't restart the router yet:** it keeps this decision in memory and would try the canary again.

1. The reason is in the router log: `k logs -l app=vllm-router --tail=-1 | grep '"canary"'`.
2. Make it permanent: `k scale deploy/vllm-canary --replicas=0`.
3. "attempts failed" with status 400: the new version refuses an option the application sends. Read `k logs deploy/vllm-canary` before you delete it.
4. "median first byte": compare "GPU KV cache size" in both startup logs. A new 0.35.0 server has 40% less than 0.19.1; after a restart, with the compile cache warm, 21% less ([vllm_upgrade.md](vllm_upgrade.md)).
5. With two equally good versions that fail 3% of the requests, about 2 rollouts in 100 are stopped by chance within 500 attempts. If nothing is wrong, try again.
