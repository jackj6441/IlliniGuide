# v1 Launch Report: evidence, learning summary, interview notes

**Date:** 2026-12-22 · **Branch:** `launch/v1` · **Requirements:** [prd_v1_launch.md](prd_v1_launch.md)

v1 已经可以部署，并在本机的 Docker Compose 和 `kind` 集群里实际运行过。**它还没有公开上线**：
没有推送、没有域名、CI 没有在 GitHub 上跑过。

## 1. Results against the PRD gates

| Gate | Result | Verdict |
|---|---|---|
| Advising eval, 100% of frozen cases | 36/36 (`evidence_only` mode) | Met, with a caveat (a) |
| Retrieval Recall@3 on v1 labels ≥ 20/22 | **16/22** | **Not met** (b) |
| Unsupported-question safety 4/4 | 4/4 | Met |
| Empty volume → ready | 32 s, images already built | Met |
| More concurrent streams than the DB pool (15), zero errors | 50 streams: 0/900 failed over three runs | Met, with a caveat (c) |
| Errors during a K8s rolling update | 0/1100 requests | Met |
| Errors when a backend pod is killed | 0/500 | Met |
| Errors when the database pod is deleted | 43/600, all 503, about 2 s | Recorded; expected with one database |

**(a)** 第一次运行是 26/36。之后只改了 label：9 条把 `likely_ready` 误写成 `ready`；
pre-12 没给已修课程，却期望 `missing_prerequisites`。答案文字没有变。它检查结论和引用，不评价 LLM 文风。

**(b)** v1 label 写于语料以 ECE 为主的时候。例如 GPU 问题只接受 ECE 408，而现在排第一的是 CS 483，
也就是同一门课的 CS 编号。我按规则写了 v2 label（接受所有带该方向 tag 的课）：semantic 22/22，keyword 20/22。
**22/22 不能当作质量指标引用**：v2 是看过 v1 结果后写的，有几题接受几十门课，而且这些 tag 本身也在被检索的文本里。

**(c)** 上游是 `scripts/fake_llm_server.py`（固定 200 ms 首 token、100 tokens），只测 gateway，不是 LLM 性能。
TTFT p50 约 0.3 s，p99 约 0.7–0.8 s。更早的一次运行有 13/300 个 503；当时机器内存耗尽，
正在大量 swap，而代码还没有记录失败原因，所以根因没有确认。之后加了失败日志，三次重跑都没有复现。

### Failure drills

| Drill | Before | After |
|---|---|---|
| LLM server killed | — | First 3 answers fall back after ~1.6 s; then the circuit breaker opens and they take 20–45 ms |
| LLM too slow (45 s to first token) | 78 s wait (30 s timeout × 3 tries) | 30 s: a timed-out generation is no longer retried |
| 120 concurrent streams, limit 64 | — | 36/360 rejected with a fast 503 + `Retry-After`; admitted p95 total 5.0 s |

### Tested with a real model

Qwen3-0.6B behind an OpenAI-compatible test server on a laptop. **不是 vLLM，也不是性能数据**，只证明 LLM 路径是通的。
它立刻暴露了一个 mock 永远发现不了的 bug：Qwen3 的 `<think>` 推理过程直接出现在用户答案里。
修复分两层：请求 vLLM 关闭 thinking，并在 client 里过滤。真实 vLLM + Qwen3 的端到端运行仍待在 ICRN 上完成。

### Still open

- vLLM end to end with this version, including the LLM and vLLM Grafana panels (they had no data in `evidence_only` mode).
- Generated-answer quality has no evaluation.
- CI on GitHub, HTTPS on a real domain, Kubernetes on a real multi-node cluster.

## 2. What you should understand

**一个请求的路径**：nginx（限流）→ FastAPI route → admission slot → router 选择工具 → 工具查 PostgreSQL →
**归还 DB connection** → LLM 解释证据（或直接渲染证据）→ SSE。

1. **事实和语言分开。** "能不能选 ECE 411" 由 AND/OR parser 决定，LLM 只负责措辞。所以 LLM 挂掉时结论仍然正确。
2. **Connection 不能跨 LLM 调用持有。** 工具用几十毫秒，生成用几秒。如果一直占着，15 个 connection 就等于最多 15 个并发聊天。
3. **Readiness ≠ liveness。** 数据库挂了应该 not ready（停止接流量），但不该重启 pod，因为重启修不好数据库。
4. **Retry 不总是好事。** 连接失败可以重试；生成超时说明 GPU 已经过载，再试只会加倍负载。
5. **`preStop: sleep`** 不是多余的：pod 被删除时，Service 停止转发和进程收到 SIGTERM 同时发生，没有这几秒就会丢请求。

**Common failure modes**：corpus 和 embedding model 不匹配（`/ready` 会拒绝）；nginx 在 K8s 里必须用 FQDN，
因为它的 resolver 不看 search domain；response 已经开始后无法再改成 503，所以工具必须在第一个字节前跑完。

**How to run / test**：见 [deployment.md](deployment.md)。后端 `python -m pytest`；真实数据库测试需要设置 `TEST_DATABASE_URL`；
答案评估 `python -m scripts.eval_advising`。

## 3. Interview Notes

### Resume bullet

> Built and containerized a RAG advising service (FastAPI, PostgreSQL/pgvector, React) covering 366 UIUC courses; kept
> 0 failed requests out of 1,100 during a Kubernetes rolling update (kind) and degraded to cited, evidence-only answers when the LLM was down.

不要写 "production Kubernetes"、"served N users" 或任何答案质量百分比，这些都没有证据。

### 60-second explanation

> "IlliniGuide answers course-planning questions. The key decision is that the LLM never decides facts: a rule-based router
> calls typed tools for prerequisites, GPA and retrieval, and the model only explains that evidence. That gives me a useful
> failure mode. If the model server dies, a circuit breaker opens and users still get a correct, cited answer, clearly
> labelled. For launch I made the corpus a versioned snapshot, so any replica can bootstrap an empty database, separated
> readiness from liveness, and tested it by restarting and killing pods under steady traffic."

### Deep-dive questions

**Level 1**

1. *What is the difference between readiness and liveness?*
   Answer: Readiness decides whether traffic is sent to a pod; liveness decides whether it is restarted. The database is part of readiness only.
2. *What is a circuit breaker?*
   Answer: After repeated failures it stops calling a broken dependency for a while, then lets one probe through. Here fallback time went from about 1.6 s to under 50 ms.

**Level 2**

3. *Why commit the data instead of scraping at deploy time?*
   Answer: A deploy should not depend on a third-party site. The catalog site had started returning a bot challenge, so scraping would have shipped an empty database. A snapshot is reviewable and can be rolled back.
4. *How do two pods bootstrap the same empty database safely?*
   Answer: A PostgreSQL advisory lock lets one load it in a single transaction; the others wait, see the matching version and exit. I tested four at once.
5. *Why reject requests instead of queueing them?*
   Answer: vLLM queues without limit, so everyone's TTFT grows. A bounded number in flight plus a fast 503 protects the requests already admitted.

**Level 3**

6. *Your Recall@3 dropped from 20/22 to 16/22. Did retrieval get worse?*
   Answer: The labels stopped matching the corpus: it grew, and correct courses such as CS 483 were not in the accepted list. But I cannot prove from v1 alone that nothing regressed, and my v2 labels were written after seeing results, so I report both and quote neither as quality. The right fix is new labels from someone who has not seen the output.
7. *What happens if the LLM fails halfway through a stream?*
   Answer: The 200 and some tokens are already sent, so I cannot return an error or retry without duplicating text. I keep the text, mark the answer `llm_truncated`, and a missing `[DONE]` means the connection itself was cut.
8. *What is the single point of failure now?*
   Answer: PostgreSQL. Deleting its pod caused about 2 s of 503s. The data can be rebuilt, so I accepted that for v1; next is managed PostgreSQL with a standby.
9. *How would you scale to 100+ concurrent users?*
   Answer: The gateway is stateless and handled 50 streams on one process. The GPU is the bottleneck: add vLLM replicas and scale on queue depth or KV-cache usage, not CPU.

### Tradeoffs

| Choice | Cost |
|---|---|
| Rule-based router and parser | Unusual phrasing can be misrouted; unclear prerequisites return "unknown" |
| Snapshot corpus | Goes stale each term until someone refreshes it |
| Embedding model inside the backend image | 2.1 GB image, but no download at start |
| Rate limit in nginx per IP | Students behind one campus NAT share a limit |

## 4. Review questions

1. 为什么 LLM 挂掉时 `/ready` 仍然返回 200？
   Answer: 没有 LLM 仍能给出证据答案；如果摘掉所有 pod，部分故障会变成全站故障。
2. 为什么 `maxUnavailable: 0`？
   Answer: 只有两个副本；先起新的、ready 之后再删旧的，容量不会减半。
3. 为什么压测要用 open loop（固定速率发送）？
   Answer: closed loop 会跟着变慢的服务器一起变慢，从而隐藏故障窗口里的请求。

## 5. Student TODO

- **必做**：给 v1 的 10 道开放题写 v3 label。先不要看任何检索结果，只读 catalog，然后跑
  `python -m scripts.eval_retrieval --cases ...`。这是唯一能得到可信 Recall 的办法。
- 选做：删掉 `infra/k8s/backend.yaml` 里的 `preStop`，在 kind 里重跑 `scripts.availability_probe`，看看会丢多少请求，并解释原因。
