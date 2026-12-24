# Agent 负载下的 vLLM：哪些设置真的有用

Status: Implemented（录制、回放、配对比较的工具，和一块 H200 MIG slice 上的测量）。不在公开网站上使用。

## English summary

An agent turn is a chain of LLM calls that resend the same growing conversation. I recorded 126 real turns of the course advisor (from scripted test conversations) and replayed them open-loop against vLLM 0.19.1 with Qwen3-14B-AWQ on a 16 GB slice of an H200. Every configuration got the same arrivals, so differences are paired.

- **Decode is the bottleneck:** 0.33 s prefill and 4.12 s decode per call, with about 75% of prompt tokens cached.
- **N-gram speculation wins:** in five-minute replays at 0.2 sessions/s the median turn falls from 9.9 to 6.7 s (−3.2 ± 0.7 s) and turns within 15 s rise from 85% to 99% (+14 ± 11 points). At 0.3 sessions/s the slice is overloaded with or without it (7% and 16% within 15 s).
- **Cost:** about $0.39 per 1,000 turns at full load, if a whole H200 rents for $5 an hour and the slice counts as a seventh. Throughput is measured, the price is an assumption, and idle hours multiply it.
- **One flag, 22% more KV cache:** vLLM reserves memory for `--max-num-seqs` sampled requests at startup, 256 by default. With 32 the cache grew from 26.5k to 32.4k tokens; turns within 15 s rose by 9 ± 4 points at 0.25 sessions/s and did not change at 0.2.
- **EAGLE-3** decodes faster, but its draft model halves the KV cache, so requests queue at the higher load.
- **No detectable effect** (3 repeats): KV offloading, priority for earlier turns, async scheduling.
- **`ngram_gpu`** is as fast but fails 7% of turns: a known vLLM bug with grammar-constrained tool calls.
- **Method:** new conversations arrive at random times whether or not the server keeps up; later calls of a turn wait for the earlier ones. Three repeats, each with its own arrivals, compared pair by pair with 95% intervals.
- **Limits:** one model, one GPU slice, scripted conversations, the table in section 4 comes from replays of about two minutes, too short to see overload settle; section 5 repeats the main result over five. "No detectable effect" means the interval includes zero, not that there is none.
- **Checks:** the same configuration run again differs by 0.0 ± 0.1 s; the n-gram gain remains when the model chooses its own output length.

## 1. 为什么普通压测回答不了这个问题

普通 LLM 压测发互不相关的请求，看每个请求的首 token 和吞吐。Agent 不是这样：

- 学生问一句，后面是**一串** LLM 调用（选工具 → 读结果 → 回答），学生等的是最后一次。
- **同一个 turn 内**，每次调用都重发前一次的全部内容，再多一点工具结果，所以几乎全部命中 cache。
- **跨 turn** 只有系统提示和工具定义（约 1.8k tokens）相同：当前问题会附上课程资料和引擎草稿，下一轮就不再带它们，从那里开始前缀就变了。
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
| 会话按开环到达 | 闭环负载在服务器变慢时自动少发请求，掩盖排队。会话**内部**仍是闭环：学生看完答案才问下一句（partly open） |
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

和默认配置（fcfs）在**同一组到达**上的差，均值 ± 95% 区间。粗体表示区间不含 0。

**注意 0.3/s 的几列**：这些回放约两分钟，排队还没涨完，所以达标率偏高（fcfs 56%，跑到五分钟只有 7%）。它们可以用来比较同一段时间里的配置，不能当作 0.3/s 的长期表现，见第 5 节。

| 配置 | KV tokens | 0.2/s：turn p50 | 0.3/s：turn p50 | 0.3/s：≤15 s | 0.3/s：排队 / 调用 | 错误 |
|---|---:|---:|---:|---:|---:|---:|
| fcfs（默认） | 30.3k | 8.8 s | 13.7 s | 56% | 0.52 s | 0 |
| **n-gram 投机（CPU）** | 26.5k | **−2.7 ± 1.1** | **−3.8 ± 1.9** | **+21 ± 5 点** | 0.18 s | 0 |
| n-gram 投机（GPU） | 26.5k | **−2.5 ± 0.7** | **−3.7 ± 2.1** | **+15 ± 14 点** | 0.20 s | 19 / 275 turn |
| EAGLE-3 投机 | 15.5k | **−3.4 ± 2.1** | **−3.4 ± 3.1** | **+17 ± 12 点** | 2.08 s | 0 |
| KV offload 到主机内存 | 30.3k | 0.0 ± 0.0 | −0.5 ± 1.8 | +5 ± 19 点 | 0.29 s | 0 |
| 先完成更早的 turn（priority） | 30.3k | 0.0 ± 0.0 | −0.1 ± 0.4 | +2 ± 8 点 | 0.40 s | 0 |
| 关闭 async scheduling | 30.3k | +0.1 ± 0.2 | +0.5 ± 1.9 | 0 ± 4 点 | 0.62 s | 0 |

完整的表（p95、prefill、decode、接受率）：[compare.md](../artifacts/agent_serving/compare.md)。

**怎么读这张表**

1. **有用的都在减少 decode 时间，因为瓶颈就在那里。** 默认配置下每次调用 prefill 0.33 s、decode 4.12 s。n-gram 投机把 decode 降到 2.71 s，prefill 几乎没变。
2. **为什么 n-gram 适合 agent**：回答会重复 prompt 里的内容（课程编号、课名、工具返回的数字），直接从 prompt 里抄草稿，接受率 39%，不需要第二个模型。它也不是免费的：vLLM 启动时按 `max_num_seqs`（默认 256）预跑采样器来估算显存，开投机还要多跑一遍 rejection sampler，所以 KV 少了 0.58 GiB（30.3k → 26.5k tokens）。
3. **EAGLE-3 说明显存就是并发。** 它接受率更高（47%），decode 最短，低负载时 p50 最低（和 n-gram 的差 −0.7 ± 1.4 s，不确定）。但草稿模型占的显存让 KV 减半，到 0.3/s 时每次调用多排队 1.91 ± 1.45 s，把 decode 省下的时间还掉一大部分，相对默认配置仍有收益，但不再比 n-gram 好。在 KV 充足的整卡上，结论可能相反。
4. **KV offload 起作用了，但没有东西可救。** 0.3/s 时 13% 的 prompt tokens 来自主机内存，总命中率却只从约 74% 到 77%；prefill 本来就只占一小部分。
5. **优先级调度没有效果**：请求都已经在同一个 batch 里，顺序不影响每一步的时间。
6. **async scheduling 在这里几乎不值钱**（关掉后 decode 每次 +0.07 s）。所以 CPU 版 n-gram 必须关掉它，也没有损失。
7. **`ngram_gpu` 和 CPU 版一样快，但有 7% 的 turn 失败。** 它显示的接受率只有 18%，是分母不同：async scheduling 每步固定登记 4 个草稿位，没找到匹配也算。看“接受的草稿 ÷ 生成的 token”，两者是 38% 和 36%。 只看延迟表会选错。原因见 [vllm_internals.md](vllm_internals.md) §5。

## 5. 决定

**稳态复核**：每档到达 300 s，去掉前后各 90 s，3 次重复。

| 新会话/秒 | turn p50，默认 → n-gram | turn p95 | ≤15 s | decode / 调用 |
|---:|---:|---:|---:|---:|
| 0.2 | 9.9 → 6.7 s（**−3.2 ± 0.7**） | 18.7 → 12.1 s（**−6.6 ± 3.4**） | 85% → 99%（**+14 ± 11**） | 4.52 → 2.94 s |
| 0.25 | 15.0 → 11.4 s（**−3.6 ± 3.1**） | 31.3 → 24.9 s（−6.5 ± 14.4） | 49% → 71%（+22 ± 28） | 6.74 → 4.96 s |
| 0.3 | 35.8 → 29.9 s（−5.8 ± 7.3） | 77.5 → 65.9 s（−11.6 ± 17.6） | 7% → 16%（+8 ± 22） | 9.34 → 7.64 s |

完整的表，以及只比较两边都测到的 turn 的结果：[steady.md](../artifacts/agent_serving/steady.md)。

- 能承受的负载下，结论不变，而且更稳：中位数少三分之一，几乎所有 turn 达标。
- 0.3/s 对这块卡是**长期过载**：到达比完成快，队伍一直变长。n-gram 把崩溃推后，但没有解决它。我原来写的 “0.3/s 达标率 56% → 76%” 是真实测量，但只是过载的前两分钟，所以不再引用。

**再加 `--max-num-seqs 32`：KV cache 多 22%，不花钱。** vLLM 启动时用 `max_num_seqs` 个假请求跑一遍采样器来估算显存峰值，默认 256 个，每个请求一行 15 万词的 logits；开投机还要多跑一遍。可是这块卡同时跑不到 25 个请求。读到这段源码后我预测降到 32 能把那部分还给 KV：实测 26,512 → 32,368 tokens。

| 新会话/秒 | n-gram → 再加 `--max-num-seqs 32`，≤15 s（只比两边都有的 turn） | 排队 / 调用 |
|---:|---:|---:|
| 0.2 | 99% → 99%（KV 没满，所以没差别） | 0 → 0 s |
| 0.25 | 66% → 75%（**+9 ± 4 点**） | 0.45 → 0.03 s |
| 0.3 | 10% → 22%（**+12 ± 5 点**） | 5.3 → 1.5 s |

- 教训：先确认队伍已经稳定，再报告一个负载的延迟。看同一次回放里前半段和后半段是否一样。

单卡、这种负载：**开 CPU 版 n-gram 投机，加 `--max-num-seqs 32`，其他保持默认。**

```bash
vllm serve Qwen/Qwen3-14B-AWQ --max-num-seqs 32 --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

**两项复核**（0.3/s，3 次重复）：

| 复核 | turn p50 | turn p95 | ≤15 s | 说明 |
|---|---:|---:|---:|---|
| fcfs 再跑一遍，和第一次比 | −0.1 ± 0.4 s | +1.1 ± 3.3 s | +2 ± 8 点 | 噪声的大小；0.2/s 时 p50 是 0.0 ± 0.1 s |
| n-gram，让模型自然停下 | −4.3 ± 4.7 s | **−11.1 ± 10.1 s** | **+26 ± 12 点** | 收益不是固定输出长度造成的 |

自然长度时 p50 的区间略微跨过 0，因为两边生成的长度不再相同，噪声更大；达标率和 p95 的改善是清楚的，接受率也没有下降（42%）。

这和本项目更早的结论不同：在 Qwen2.5-3B 上，并发 4 以上时 n-gram 反而慢 6–14%（[inference report](inference_optimization_report.md) §7）。模型、prompt 和输出都不一样，所以不能把一次测量推广到所有负载。规则是用自己的 trace 测。

**每 1,000 个 turn 要多少钱**

Status: Partial（吞吐是实测；租价是假设；没有真实账单）。

只有达标的吞吐才算数：目标是 90% 的 turn 在 15 秒内。

| 配置，新会话/秒 | ≤15 s | 达标吗 | 完成的 turn / 小时 | 每 1,000 turn |
|---|---:|---|---:|---:|
| 默认，0.2 | 85% | 否（点估计） | 1,800 | 不算：要更低的负载才达标，所以更贵 |
| **n-gram，0.2** | 99% | 是 | 1,830 | **约 $0.39** |
| n-gram，0.25 | 71% | 否 | 2,820 | 不算 |

**一张卡最多能接多少**（90% 的 turn 在 15 秒内，每档 300 s，3 次重复）：

| 新会话/秒 | 默认配置 | 部署的配置（n-gram，`--max-num-seqs 32`） |
|---:|---:|---:|
| 0.1 | 95 ± 14% | – |
| 0.15 | 87 ± 19% | – |
| 0.2 | 85% | 99 ± 2% |
| 0.225 | – | **89 ± 6%** |
| 0.25 | 49% | 77 ± 8% |

所以部署的配置大约在 0.22 到顶，默认配置在 0.1 到 0.2 之间，点估计约 0.13。调参大约多接一半到一倍的学生，但区间很宽（低负载时每次回放只有 12–55 个 turn），所以不给精确倍数。数据：[capacity.csv](../artifacts/agent_serving/capacity.csv)。

算法：`每小时租价 ÷ 每小时完成的 turn × 1,000`。假设整张 H200 每小时 $5，slice 按 1/7 算，即 $0.71。2026 年秋的公开报价大约在 $3.85 到 $10.85 之间（[比价页](https://www.thundercompute.com/blog/nvidia-h200-pricing)，没有逐家核对），换算后是 $0.30 到 $0.85。

- **这是满载时的下限。** 一小时只来 180 个 turn 时，单价是 10 倍。选课咨询的流量集中在几周里，所以闲时缩容比再快 10% 更省钱。
- **和托管 API 比**：每个 turn 平均 6,665 个输入 token、211 个输出 token。API 价格是每百万输入 $a、输出 $b 时，1,000 个 turn 要 `6.7a + 0.21b` 美元。b = 4a 时，a 高于约 $0.05，自托管在满载下才便宜。所以这个项目自托管的理由不是省钱，而是能控制版本、约束和数据，以及学习。
- slice 通常不能单独租，整卡上的吞吐也不是 slice 的 7 倍，要重测。

## 6. 不能从这里得出的结论

- 一个模型、一块 1/7 的 GPU、一组录下的课程咨询对话。换成长输出的负载，或者 KV 更大的卡，排序可能不同。
- 每个配置 3 次重复。区间很宽的行表示 “没看出差别”，不是 “证明没有差别”。
- MIG 的邻居可能共用内存带宽以外的资源，不受我控制。

## 7. 怎么重现

录下的 trace 含完整提示，没有公开。公开的是它的形状 [trace_shape.json](../artifacts/agent_serving/trace_shape.json)：每条消息的长度、和之前哪条消息开头相同、token 数和停顿，没有任何文字。它够路由仿真用（结果和完整 trace 逐位相同），但不能发给真模型。真机回放要自己录：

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

### Resume bullet

见 [resume_bullets.md](resume_bullets.md)。

### 60-second explanation

> "Standard LLM benchmarks send independent requests, but an agent turn is a chain of calls, so I recorded real agent turns and replayed the sessions as open-loop arrivals against vLLM on a slice of an H200. Every configuration got the same arrivals, so I could compare them pair by pair. The first thing I learned is where the time goes: with a 75 percent prefix cache hit rate, prefill was a third of a second per call and decode was four seconds. That predicted the results. Priority scheduling and KV offloading did nothing I could measure. N-gram speculation cut the median turn from 9.9 to 6.7 seconds with no extra model. EAGLE-3 decoded even faster, but its draft head halved the KV cache, so at higher load requests queued and it was no better than n-gram."

### Deep-dive questions

1. *(L1) TTFT、TPOT 和 turn 延迟有什么区别？*
   Answer: TTFT 是第一个 token 的等待时间，TPOT 是之后每个 token 的时间，两者描述一次调用。Turn 延迟是学生从提问到看到答案，包含多次调用和工具时间，是用户真正感受到的。
2. *(L2) 你的负载真的是开环吗？到稳态了吗？*
   Answer: 会话到达是开环：真实用户不会因为服务器慢就少来。会话内部是闭环，因为人要先看到答案。所以慢的配置会让后面的问题来得更晚，两次回放测到的 turn 不完全相同；我用 `agent_compare --same-turns` 只比较两边都有的 turn。稳态是审查时发现的问题：一个会话约 50 秒，而最早的回放只预热 20 秒，延迟偏乐观（0.3/s 的 p50 是 13.7 s，去掉前 50 秒后是 15.7 s）。n-gram 的收益没有消失，从 −3.9 变成 −4.6 s（[same_turns.md](../artifacts/agent_serving/same_turns.md)；§4 的 −3.8 包含只有一边有的 turn，所以差 0.1）。后来又跑了五分钟的回放：0.2/s 的结论更稳（−3.2 ± 0.7 s），而 0.3/s 其实是长期过载，两分钟看不出来（§5）。
3. *(L2) 只有 3 次重复，怎么敢下结论？*
   Answer: 每个配置收到完全相同的到达和停顿，逐次相减去掉了最大的噪声来源。区间按 3 对数据的 t 分布算，所以很宽；只对不含 0 的下结论。也有代价：比较了 6 个配置、多个指标，偶尔会有假阳性，所以我只看事先选定的主指标 turn p50，而且要求两个负载方向一致。
4. *(L3) 投机解码在大 batch 时不是会变慢吗？*
   Answer: 会，当算力成为瓶颈时，被拒绝的草稿是浪费。这里同时运行的请求最多不到 20 个，14B 的 AWQ 模型每一步主要在读权重，多验证 4 个位置很便宜。我在更小的模型上测到过相反的结果。
5. *(L3) 为什么 offload 命中了 13% 却没有变快？*
   Answer: 它省的是重算 prefill，而 prefill 每次只有 0.4 s，占总时间不到一成。Amdahl's law：先看时间花在哪，再选优化。
6. *(L3) 如果负载翻倍，你会怎么做？*
   Answer: 先加副本，再用前缀路由保住命中率（[router.md](router.md)）。单卡上 0.3/s 已经用满 KV，n-gram 把拐点往后推，但不能取消它。

7. *(L3) 第二个 turn 的哪些 token 命中 cache？为什么不把历史做成只追加？*
   Answer: 只有系统提示和工具定义，约 1.8k。我只把资料和草稿附在当前问题上，下一轮去掉。只追加可以让上一轮全部命中，但旧的资料和工具结果会一直留在 prompt 里：占更多 KV、更容易超出上下文，也可能让模型引用过期的资料。这里 prefill 每次只有 0.33 s、decode 超过 4 s，所以省 prefill 不值得。如果 prompt 有几万 token，结论会反过来。

### Tradeoffs

- 固定输出长度让配置之间可比，但强迫模型在本该停的地方继续写，可能更容易被 n-gram 猜中，所以另外用自然长度复核。
- 录制的对话让每个配置做同样的工作，但看不到“更快的回答改变用户行为”这类效果。

### Failure modes

- `vllm:prefix_cache_*` 在排队时会重复计数，第一版的命中率因此偏低；现在用 `prompt_tokens_cached`。
- HTTP 200 的流里也可能带错误事件。客户端如果只看状态码，`ngram_gpu` 的失败就看不到。

### Student TODO

把 `num_speculative_tokens` 改成 2 和 8 各跑一次，先写下你预测的接受率和 decode 时间，再对照结果。
