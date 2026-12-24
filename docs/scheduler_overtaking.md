# 让小请求越过卡住的队首：一个 vLLM scheduler 插件

Status: **Implemented**（插件、测试、真机实验）；**不部署**，因为没有明显收益。

## English summary

vLLM 0.19.1 stops admitting at the first waiting request that does not fit into the free KV cache, so everyone behind it waits, even a follow-up call that is almost fully cached. (The order is not strictly first come, first served either: requests that need a grammar are always visited first.) I wrote a scheduler plugin (`--scheduler-cls`, about 50 lines, no copied vLLM code) that lets one of the next 8 requests pass; it passes each waiting request at most 8 times. **Before running it on the GPU, the simulator predicted no visible change of median or p95** and at most 2 points more turns within 15 s. **On the GPU** it was the same at 0.2 and 0.25 sessions/s; at 0.3, overloaded, 5 ± 4 points more turns finished in time (7 to 12%), while p95 was higher in all three repeats (+17 ± 28 s). I do not deploy it: on the deployed configuration, refusing some new turns gains 47 points at the same arrival rate.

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

默认配置（没有 n-gram，和预测时一样），每档 300 秒到达，3 次重复，与原版逐次相减：

| sessions/s | turn p50 | turn p95 | ≤15 s | 排队 / 调用 |
|---:|---|---|---|---|
| 0.2 | 9.9 s，−0.1 ± 0.2 | 18.8 s，+0.1 ± 0.7 | 85%，+0 ± 0 点 | 0 |
| 0.25 | 14.9 s，−0.1 ± 0.7 | 31.3 s，−0.0 ± 3.3 | 51%，+2 ± 5 点 | 0.60 s，−0.05 ± 0.22 |
| 0.3 | 33.3 s，−2.5 ± 3.4 | 94.9 s，+17.4 ± 27.6 | 12%，**+5 ± 4 点** | 6.56 s，**−0.44 ± 0.19** |

插件确实在工作：日志里一共越过 451 次。

和预测比（0.3/s，预测是 600 秒，真机是 300 秒，所以只比方向）：

- p50 没有明显变化：**预测对了**。
- 达标率小幅上升：方向对，真机比预测（+1.8 ± 0.9）大一些，但区间重叠。
- p95 预测不变；真机三次都变差（76→81、77→104、80→99 秒），虽然区间跨过 0。这符合“把等待转移给别人”：小请求先走，大请求等得更久。

**决定：不部署。** 只有过载时才有差别，而过载时更有效的是少接：在部署的配置上，拒绝一部分新 turn 让达标率多 47 点（[router.md](router.md) 第 8 节）。为 5 个点维护一个依赖 vLLM 内部接口的插件不划算。

## 4. Interview notes

**60 seconds:** "vLLM stops admitting at the first request that doesn't fit in the KV cache, so small follow-up calls wait behind a big prompt. I wrote a scheduler plugin that lets them pass, with a limit so nobody starves. Before I ran it, my simulator said it would hardly matter, because queues only form under overload and reordering adds no throughput. The GPU agreed: no change below overload, five points at overload, and a longer tail. So I didn't ship it, and put the effort into refusing work instead."

1. *(L1) 什么是 head-of-line blocking？*
   Answer: 队首的请求进不去，后面本来能进的也只能等。
2. *(L2) 为什么要限制被越过的次数？*
   Answer: 否则小请求不断到来时，大 prompt 可能永远等不到。计数记在被越过的请求上，满 8 次就不再让人越过它。
3. *(L3) 你花时间写了插件又不用，学到什么？*
   Answer: 先仿真再写会更省时间。瓶颈是总吞吐，不是顺序；调度只能重新分配等待。要提高达标率，要么少接，要么让每一步更快。

**Failure modes**：插件继承 `AsyncScheduler`，升级 vLLM 时内部方法可能改名；测试只覆盖规则本身，接口部分要在真引擎上启动一次才知道。

**Student TODO**：把越过上限从 8 改成 2，用仿真预测 p95 会怎么变，再解释为什么。
