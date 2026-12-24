# 让小请求越过卡住的队首：一个 vLLM scheduler 插件

Status: **Partial** — 插件和测试已完成；模拟预测已写下；真机结果待填。

## English summary

vLLM 0.19.1 stops admitting at the first waiting request that does not fit into the free KV cache, so everyone behind it waits, even a follow-up call that is almost fully cached. (The order is not strictly first come, first served either: requests that need a grammar are always visited first.) I wrote a scheduler plugin (`--scheduler-cls`, about 50 lines, no copied vLLM code) that lets one of the next 8 requests pass; it passes each waiting request at most 8 times. **Before running it on the GPU, the simulator predicted no visible change of median or p95** and at most 2 points more turns within 15 s.

## 1. 问题和做法

- vLLM 0.19.1 的 `Scheduler.schedule()` 遇到第一个放不下的等待请求就 `break`（head-of-line blocking）。
- 直觉：agent 的后续调用前缀几乎全在 cache 里，只要几个块，却要陪着一个长 prompt 等。
- 插件在 `super().schedule()` 之前看一眼队首。放不下时，把后面 8 个里第一个放得下的移到队首。**被越过的每个请求**都记一次，满 8 次就不再让人越过。
- 判断“放得下”用的是 vLLM 自己的 `can_fit_full_sequence`，但直接查 `find_longest_cache_hit`，不走 `get_computed_blocks`，否则会污染 prefix cache 指标。

**vLLM 0.19.1 其实不是严格的先来先服务。** 需要语法约束的请求进的是另一个队列 `skipped_waiting`，而 FCFS 策略总是先看它（`_select_waiting_queue_for_scheduling`）。在这个应用里，每个 turn 的**首次调用**用 `tool_choice: required`，需要语法；后续调用用 `auto`，不需要。所以排队时，新来的 turn 会插到做了一半的 turn 前面，而且没有次数上限。插件只保证**自己**不会让谁饿死，这个行为它不改。

第一版插件和模拟器都没有考虑到这一点，是审查时读源码发现的：

| 第一版的错误 | 现在 |
|---|---|
| 只给队首记次数，排在中间的请求可以被无限越过 | 每个被越过的请求都记 |
| 语法已经编译好、但状态还没更新的请求不能越过别人 | 直接看语法是否就绪 |
| 队首在等语法时什么都不做，而 vLLM 会跳过它 | 也跳过它，看下一个 |
| 模拟器只有一个队列 | 两个，约束请求在前 |

代码：`backend/serving/overtake.py`（规则，不依赖 vLLM，可单测）、`backend/serving/vllm_scheduler.py`（接到 vLLM 上）、`backend/tests/test_overtake.py`。

## 2. 预测（2026-12-24，真机实验之前）

模拟引擎，单副本，600 秒，6 组到达，与原版 vLLM 逐组相减：

| sessions/s | 上限 | turn p50 | turn p95 | ≤15 s |
|---:|---:|---|---|---|
| 0.3 | 8 | 66.7 s，+1.1 ± 3.8 | 148 s，−0.5 ± 12.8 | 7.4%，+1.8 ± 0.9 点 |
| 0.35 | 8 | 94.6 s，+1.7 ± 2.7 | 216 s，−7.8 ± 17.2 | 3.7%，+0.6 ± 0.5 点 |
| 0.4 | 8 | 126 s，+5.1 ± 5.4 | 281 s，+5.3 ± 10.5 | 0.4%，+0.2 ± 0.2 点 |

这是第二次预测，也写在真机实验之前。第一次用的是只有一个队列的模拟器，预测 p95 会变差（0.3/s：+14.7 ± 10.1 s），见 git 历史 `8088e88`。

可能的原因：排队只在过载时出现，而过载时缺的是总吞吐。换顺序不增加吞吐，只是把等待转移给别人。

另外两个从模拟得到的提示：

- 0.3/s 对单副本是**长期过载**，跑 10 分钟时中位延迟到约 60 s，没有稳态。2 分钟的回放只看到了开头。
- 加上第二个队列后，同样的到达 p50 从 59.6 变成 66.7 s（0.3/s），也就是说“首次调用优先”在过载时可能让 agent 更慢。这一条只有模拟证据。

## 3. 真机结果

待填。
