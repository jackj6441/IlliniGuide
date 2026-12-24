# Agent 负载下的 vLLM：哪些设置真的有用

Status: Implemented（录制、回放、配对比较的工具，和一块 H200 MIG slice 上的测量）。不在公开网站上使用。

## 1. 为什么普通压测回答不了这个问题

普通 LLM 压测发互不相关的请求，看每个请求的首 token 和吞吐。Agent 不是这样：

- 学生问一句，后面是**一串** LLM 调用（选工具 → 读结果 → 回答），学生等的是最后一次。
- 每次调用都重发系统提示、工具定义和整段对话，再多一点新内容。
- 两句话之间学生在读答案，这段对话的 KV cache 闲着，可能被别人挤掉。

所以要看的是 **turn 延迟**，要调的是影响整串调用的设置。

**初学者解释**：普通压测像测收银台扫一件商品要多久。Agent 像一个顾客来回跑四趟，每趟都把整个购物车重新放上去。重要的是他多久能离开，而不是某一次扫描多快。

## 2. 方法

```text
record  真实服务（路由、工具、提示、grounding check）回答一组问题，录下每次发给 LLM 的请求
replay  新会话按 Poisson 到达；会话内按原顺序发送；每次调用之间等录下的工具时间；
        turn 之间等随机的 “阅读时间”（平均 10 s）
compare 每个配置用同一组到达时间和停顿，逐次相减，再求 95% 区间
```

录下的负载（Qwen3-14B-AWQ，46 个会话）：

| | |
|---|---:|
| turn | 126 |
| LLM 调用 | 268（每个 turn 2.13 次，最多 4 次） |
| prompt tokens，p50 / p95 | 3,127 / 4,494 |
| 输出 tokens，p50 / p95 | 76 / 220 |
| 工具时间，turn 内两次调用之间的平均 | 9 ms |

几个让结果可信的细节：

| 做法 | 不这样做会怎样 |
|---|---|
| 输出长度固定为录制时的长度 | 某个配置只是因为答得短就 “更快” |
| 每个配置重新启动服务器 | 上一个配置留下的 cache 帮了下一个 |
| 会话的第一句话带唯一标记 | 重复回放同一段对话会全部命中 cache；系统提示仍然共享，和生产一样 |
| 开环到达 | 闭环负载在服务器变慢时自动少发请求，掩盖排队 |
| 逐次配对比较 | 不同到达序列之间的差距（p50 从 7 s 到 11 s）比配置之间的差距还大 |

工具：`backend/scripts/agent_bench.py`、`backend/scripts/agent_compare.py`、`scripts/agent_matrix.sh`。

硬件：H200 NVL 的 MIG 1g.18gb slice（16 GiB，16 个 SM）。vLLM 0.19.1，Qwen3-14B-AWQ，KV cache 30,304 tokens，大约够 10 段对话。

## 3. 这块卡能承受多少

目标（SLO）：一个 turn 在 15 秒内结束。

| 新会话/秒 | 达标率 | 每次调用的排队时间 |
|---:|---:|---:|
| 0.2 | 90% | 约 0 s |
| 0.35 | 19% | 4.0 s |

（每档一次，用来找拐点，不是精确值。）

负载只加了 75%，系统就从好用变成不能用。原因是一个循环：对话变多 → 每一步的 batch 变大、每个 token 变慢 → 每次调用占着 KV 更久 → KV 满了，新调用排队 → 同时在线的对话更多。

拐点之前，时间花在 **decode**：每次调用排队约 0 s、prefill 0.33 s、decode 4.2 s。后面的比较都要对着这个数字看。

## 4. 比较

@@TABLE@@

@@READING@@

## 5. 决定

@@DECISION@@

## 6. 不能从这里得出的结论

- 一个模型、一块 1/7 的 GPU、一组录下的课程咨询对话。换成长输出的负载，或者 KV 更大的卡，排序可能不同。
- 每个配置 3 次重复。区间很宽的行表示 “没看出差别”，不是 “证明没有差别”。
- MIG 的邻居可能共用内存带宽以外的资源，不受我控制。

## 7. 怎么重现

```bash
cd backend && .venv/bin/python -m scripts.agent_bench record evaluation/conversations_dev.v1.json trace.json.gz --parallel 4
```

```bash
bash scripts/agent_matrix.sh trace.json.gz out 'fcfs|none|' 'noasync|none|--no-async-scheduling'
```

```bash
cd backend && .venv/bin/python -m scripts.agent_compare ../out/fcfs ../out/noasync
```

每次调用在引擎里的时间来自 vLLM 的 `/metrics`；应用端每个 turn 写一行 JSON（`agent_turn`），列出每一步的毫秒数，`request_id` 会一直传到 vLLM 的日志。

## Interview Notes

@@NOTES@@
