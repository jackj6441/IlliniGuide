# 追踪：一次 agent turn 的时间花在哪

Status: **Implemented**（应用、路由器、测试）。真 vLLM 0.19.1 上跑过 5 个 turn（第 4 节）。集群里没有部署 collector（**Planned**）。

## English summary

One agent turn is 1 to 5 LLM calls plus tool calls, spread over three processes: the app, the router and vLLM. A histogram says that turns are slow; a trace says why this one was. I use OpenTelemetry with W3C `traceparent` headers: the app opens a span per turn and per step, the router opens one per attempt, and vLLM, which already speaks OpenTelemetry, adds its own with queue, prefill and decode time.

- **Off by default.** Without `OTEL_EXPORTER_OTLP_ENDPOINT` nothing is exported, and the code works without the packages.
- **One span per attempt, not per request.** A retry is the interesting case; one span would hide it.
- **No text in spans.** Only names, counts and times. An exception leaves its type, not its message. A test checks this.

## 1. 有了指标和日志，为什么还要 trace

| | 回答什么 | 答不了什么 |
|---|---|---|
| 指标（Prometheus） | 现在有多少 turn 超过 15 秒 | 为什么是这一个 |
| 日志（request id） | 这个请求经过了什么 | 要手工对三个进程的时间 |
| trace | 这个 turn 的 12 秒：排队 5 秒、decode 6 秒、工具 0.1 秒 | 总体有多常见 |

**初学者解释**：指标是全班平均分，trace 是一个学生的答卷，写着每道题花了几分钟。

## 2. 结构

```text
agent_turn                    应用：一次提问（outcome、llm_calls、request_id）
├─ advisor                    规则引擎
├─ llm_chat  round=1          应用看到的一次 LLM 调用
│  ├─ route  attempt=1        路由器：选了哪个副本、匹配多少块、为什么失败
│  └─ route  attempt=2        重试
│     └─ llm_request          vLLM 自己的 span：排队、prefill、decode
├─ search_courses             工具
└─ llm_chat  round=2
```

连接靠一个 HTTP header：`traceparent: 00-<trace id>-<parent span id>-01`。每一层把自己的 span id 填进去再往下传，下一层就成为它的孩子。路由器没开追踪时原样转发，所以链条不会断。

## 3. 决定

- **span 从哪里开始**：在 `agent_turn`，不在 HTTP middleware。流式响应时 middleware 在第一个字节就结束了，量不到整个 turn。
- **`route` 什么时候结束**：最后一个字节之后，和路由器释放副本在同一处，所以客户端中途离开也会结束。
- **vLLM 的 span 不加进我的代码**：0.19.1 已经有 `--otlp-traces-endpoint`，请求结束时发一个 `llm_request`，阶段时间放在属性里。它不读内容，只有长度和时间。
- **新依赖**：`opentelemetry-sdk` 和 OTLP HTTP exporter，放在可选的 `tracing` 组里。自己写 header 传递不难，但 vLLM 和所有后端都用 OTLP，所以用标准库。公网站点不装它。
- **不设全局 provider。** 评审发现：新版 FastAPI 看到全局 provider 就会自己开始记录，每个健康检查 3 个 span，还把 URL 的 query 原样记下来。所以 provider 只放在自己的模块里，测试检查框架没有多出 span。
- **退出前要发完。** span 每 5 秒批量发一次，而 uvicorn 收到 SIGTERM 后直接被信号结束，等不到 `atexit`。Pod 被换掉前的最后几秒往往最重要，所以在 lifespan 结束时调用 `shutdown()`。
- **回答来自哪里**：`outcome` 是 `accepted`、`rewritten`，还是 `engine`（规则引擎本来就该回答）。LLM 失败、被拒绝或过载时，学生仍得到引擎的回答，但 span 标成错误，这样按错误采样时不会漏。
- **采样**：默认全部记录。流量大时设 `OTEL_TRACES_SAMPLER=parentbased_traceidratio`；头部采样会漏掉少见的慢请求，那时要在 collector 里做 tail sampling。

## 4. 怎么运行

不用安装 Jaeger：`scripts/trace_view.py` 能接收 OTLP，再画成文字瀑布图。

```bash
cd backend && VLLM_URL=http://localhost:8000 MODEL_NAME=Qwen/Qwen3-14B-AWQ PY=.venv/bin/python scripts/trace_turns.sh /tmp/traces
```

**真 vLLM 上的例子**（H200 16 GB 切片，刚启动的引擎，第一个问题）：

```text
gateway: agent_turn                   6.81 s |########################################| outcome=accepted llm_calls=2
  gateway: advisor                    0.00 s |#                                       |
  gateway: llm_chat                   4.94 s |#############################           | prompt_tokens=2331 completion_tokens=33
    vllm-router: route                4.90 s |#############################           | replica=http://localhost:8000 attempt=1 matched=0 blocks=16 status=200
      vllm: llm_request               4.90 s |#############################           | prompt_tokens=2331 completion_tokens=33
        queue                         0.48 s |###                                     |
        prefill                       2.89 s |   #################                    |
        decode                        1.14 s |                    #######             |
  gateway: course_details             0.00 s |                             #          |
  gateway: llm_chat                   1.78 s |                             ########## | prompt_tokens=2775 completion_tokens=64
    vllm-router: route                1.78 s |                             ########## | replica=http://localhost:8000 attempt=1 matched=16 blocks=19 status=200
      vllm: llm_request               1.77 s |                             ########## | prompt_tokens=2775 completion_tokens=64
        queue                         0.00 s |                             #          |
        prefill                       0.17 s |                             #          |
        decode                        1.60 s |                              ######### |
```

- 6.8 秒里，第一次调用占 4.9 秒，其中 prefill 2.9 秒。后面的 turn 里，长度相近的第一次调用是 0.16 和 0.66 秒，那时 16 块里已有 13 块在缓存里。这个引擎刚启动，prefix cache 是空的，也可能有第一次执行的预热开销，这条 trace 分不开两者。
- 路由器的 `matched=0` 和它对得上；第二次调用 `matched=16`，prefill 0.17 秒。
- 应用到路由器之间约 0.04 秒，路由器自己不到 0.01 秒，工具也不到 0.01 秒。引擎热起来以后，大部分时间是 decode（最后一个 turn 7.8 秒里有 5.8 秒），所以下一步该优化的是 decode，不是路由器。

另外 4 个同时到达的 turn：[traces_real_vllm.txt](../artifacts/agent_serving/traces_real_vllm.txt)。

引擎启动时要加：`OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf` 和 `--otlp-traces-endpoint http://localhost:4318/v1/traces`。

测试：`python -m pytest -q tests/test_tracing.py`。

## 5. Interview notes

**60 seconds:** "A turn crosses three processes. I propagate the W3C trace context, so the app's step, the router's attempt and vLLM's own span form one tree. When a turn is slow I can see whether it waited in vLLM's queue, decoded a long answer, or was retried on another replica."

1. *(L1) What is a span?* Answer: 一段有名字、开始和结束时间的工作，还记着谁调用了它。同一个 trace id 的 span 组成一棵树。
2. *(L2) How does vLLM know which trace a request belongs to?* Answer: 它从请求头读 `traceparent`，存进请求，结束时用它作为 `llm_request` 的 parent。
3. *(L2) Why one span per attempt?* Answer: 重试是最需要解释的情况。合成一个 span 的话，只看得到“慢了 20 秒”，看不到前一个副本卡住了。
4. *(L3) You sample 1% of traces. A user reports one slow turn. Now what?* Answer: 头部采样多半没有它。request id 仍在每一层的日志里，可以手工对；要保证慢的都在，就让 collector 做 tail sampling，等 trace 完整后再按时长和错误决定留不留，代价是 collector 要先存下全部 span。
5. *(L3) Can you add the spans up to get the turn's time?* Answer: 顺序执行的可以，并行的会重复计。还有时钟：三个进程在不同机器上时，child 可能看起来比 parent 先开始，所以跨机器只比较时长，不比较时刻。

**Failure modes**

- collector 挂了：span 在后台批量发送，队列满了就丢，请求不受影响。
- 路由器或代理删掉 `traceparent`：vLLM 的 span 变成单独的 trace。

**Student TODO**：把 `trace_turns.sh` 里的一个问题改成中文，看翻译步骤多花多少时间。
