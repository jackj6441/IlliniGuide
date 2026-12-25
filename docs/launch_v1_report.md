# v1 Launch Report: evidence and learning summary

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

## 3. Review questions

1. 为什么 LLM 挂掉时 `/ready` 仍然返回 200？
   Answer: 没有 LLM 仍能给出证据答案；如果摘掉所有 pod，部分故障会变成全站故障。
2. 为什么 `maxUnavailable: 0`？
   Answer: 只有两个副本；先起新的、ready 之后再删旧的，容量不会减半。
3. 为什么压测要用 open loop（固定速率发送）？
   Answer: closed loop 会跟着变慢的服务器一起变慢，从而隐藏故障窗口里的请求。
