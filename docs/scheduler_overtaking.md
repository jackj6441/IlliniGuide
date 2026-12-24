# 让小请求越过卡住的队首：一个 vLLM scheduler 插件

Status: **Partial** — 插件和测试已完成；模拟预测已写下；真机结果待填。

## English summary

vLLM admits waiting requests strictly in order. If the first one does not fit into the free KV cache, everyone behind it waits, even a follow-up call that is almost fully cached. I wrote a scheduler plugin (`--scheduler-cls`, about 40 lines, no copied vLLM code) that lets one of the next 8 requests pass, at most 8 times per waiting request. **Before running it on the GPU, the simulator predicted that it would not help**: slower median and p95, 1–2 points more turns within 15 s.

## 1. 问题和做法

- vLLM 0.19.1 的 `Scheduler.schedule()` 遇到第一个放不下的等待请求就 `break`（head-of-line blocking）。
- 直觉：agent 的后续调用前缀几乎全在 cache 里，只要几个块，却要陪着一个长 prompt 等。
- 插件在 `super().schedule()` 之前看一眼队首。放不下时，把后面 8 个里第一个放得下的移到队首。每个请求最多被越过 8 次，之后恢复严格的 FCFS，所以不会饿死。
- 判断“放得下”用的是 vLLM 自己的 `can_fit_full_sequence`，但直接查 `find_longest_cache_hit`，不走 `get_computed_blocks`，否则会污染 prefix cache 指标。
- 等待语法编译的请求在另一个队列 `skipped_waiting` 里，两个队列都要看。

代码：`backend/serving/overtake.py`（规则，不依赖 vLLM，可单测）、`backend/serving/vllm_scheduler.py`（接到 vLLM 上）、`backend/tests/test_overtake.py`。

## 2. 预测（2026-12-24，真机实验之前）

模拟引擎，单副本，600 秒，6 组到达，与 FCFS 逐组相减：

| sessions/s | 上限 | turn p50 | turn p95 | ≤15 s |
|---:|---:|---|---|---|
| 0.3 | 8 | 59.6 s，+3.0 ± 4.0 | 115 s，+14.7 ± 10.1 | 8.3%，+1.9 ± 0.8 点 |
| 0.35 | 8 | 82.9 s，+4.9 ± 3.6 | 166 s，+14.1 ± 11.6 | 4.0%，+0.7 ± 0.6 点 |
| 0.4 | 8 | 109 s，+8.9 ± 4.2 | 217 s，+10.0 ± 9.8 | 0.7%，+0.3 ± 0.4 点 |

可能的原因：排队只在过载时出现，而过载时缺的是总吞吐。换顺序不增加吞吐，只是把等待转移给长请求，还让 batch 更大、每个 token 更慢。

模拟还说明了一件更重要的事：0.3/s 对单副本是**长期过载**，跑 10 分钟时中位延迟到约 60 s，没有稳态。2 分钟的回放只看到了开头。

## 3. 真机结果

待填。
