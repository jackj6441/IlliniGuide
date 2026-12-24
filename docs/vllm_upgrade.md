# 升级 vLLM：0.19.1 → 0.35.0 前要检查什么

Status: **Partial** — 行为、显存和默认参数下的延迟已测；调过参数的 0.35.0 延迟待填。生产配置仍是 0.19.1。

## English summary

I replayed the same recorded agent traffic against vLLM 0.19.1 and 0.35.0 (Qwen3-14B-AWQ, 16 GB H200 slice) before touching the deployment. Same flags, two surprises:

- **Less KV cache.** 17.4k tokens instead of 30.3k, because 0.35.0 counts CUDA graphs and peak activations in the memory budget. At 0.3 sessions/s the median turn got 4.1 ± 3.5 s slower.
- **Other decisions.** With `tool_choice="required"` the model chose a different tool in 26% of calls and different arguments in 58%, while two runs of the same version agree 100%. Cause: 0.35.0 constrains such calls to the model's own `<tool_call>` format instead of a JSON array. Switching that off (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`) brings the agreement back to 99%.
- **Different, not worse:** on 60 labelled questions both versions choose the right tool 55 times.
- By default 0.35.0 no longer enforces argument schemas for `required`; `--tool-strict-level parameter` does.

The comparison is now a gate, `scripts.upgrade_gate`: it fails on lost KV cache, on errors, and on decisions that changed unless labelled questions show they are not worse.

- **Method:** 268 recorded LLM calls, greedy, each configuration twice, so that the noise is known first; then paired replays with the same arrivals for latency.
- **Limits:** one model, one GPU slice, 123 forced tool calls. 60 labelled questions show a large loss of quality, not one of a few percent. The deployment still runs 0.19.1.

## 1. 为什么升级要测“行为”

升级推理引擎时，大家会比吞吐和延迟。但 agent 的第一步是选工具，选得不同，后面的一切都不同，而 HTTP 状态、延迟和错误率都看不出来。

**初学者解释**：换了一个新厨师，上菜速度一样，也没有退菜，但同样的点单他做了另一道菜。只看计时器永远发现不了。

做法：把录下的 268 次 LLM 调用按贪心解码各发一次，比较工具名、参数和文本。先用**同一版本跑两次**量出噪声，再看新版本。

## 2. 行为：差异从哪来

和 0.19.1 的一致率：

| 配置 | `required` 工具相同 | `required` 参数相同 | `auto` 和纯文本：文本相同 |
|---|---:|---:|---:|
| 0.19.1 再跑一次 | 100% | 100% | 100% |
| 0.19.1 + n-gram 投机 | 100% | 100% | 90% |
| **0.35.0 默认** | **74%** | **42%** | 91% |
| 0.35.0，`VLLM_ENFORCE_STRICT_TOOL_CALLING=0` | 99% | 99% | 91% |

读法：

1. 文本约 10% 不同，和同版本里开投机解码一样多，是批次形状和 kernel 改变带来的浮点误差，不用担心。
2. `required` 的差异远大于这个噪声，而且一个开关就能消除。对照实验只改了这一个变量，所以这就是原因。

机制（两个版本的源码）：

| | 0.19.1 | 0.35.0 |
|---|---|---|
| `required` 的约束 | 整个输出必须是 JSON 数组 `[{"name":…,"parameters":…}]` | structural tag：必须是模型自己的格式 `<tool_call>{"name":…,"arguments":…}</tool_call>` |
| 参数的 schema | 总是强制 | 默认不强制，除非工具写了 `strict: true` 或服务器开 `--tool-strict-level parameter` |

约束只是把不合法的 token 屏蔽掉，但开头几个 token 不同，后面的概率分布就不同。Qwen 训练时见到的是 `<tool_call>`，JSON 数组对它来说是陌生的写法。

## 3. 不同，但有没有变差？

60 道有标注的问题（开发集，见 [results.md](../artifacts/tool_calls/results.md)），每个配置两次，结果相同：

| 配置 | 选对工具 | 过滤条件全对（应用检查后） | 违反 schema 的请求（268 次里） |
|---|---:|---:|---:|
| 0.19.1 | 55/60 | 37/39 | 1 |
| 0.35.0 默认 | 55/60 | 38/40 | 3 |
| 0.35.0 旧约束 | 55/60 | 37/39 | 1 |
| 0.35.0 `--tool-strict-level parameter` | 55/60 | 38/40 | 0 |

没有看出质量差别。60 道题能发现大的退步，发现不了几个百分点的。
新出现的违规是 `subject: "MATH"`，而 schema 只允许 ECE 和 CS。应用会用 Pydantic 再检查一遍参数，所以代价是多一次调用，不是错误答案。**引擎的约束是优化，不是安全边界。**

## 4. 显存：同样的参数，KV 少了 43%

`--gpu-memory-utilization 0.93`，Qwen3-14B-AWQ：

| 配置 | KV tokens |
|---|---:|
| 0.19.1 | 30,304 |
| 0.19.1 + n-gram | 26,512 |
| 0.35.0 | 17,408 |
| 0.35.0，不指定比例（默认值） | 23,552 |
| 0.35.0 + n-gram | 15,872 |

0.35.0 把 CUDA graph 和激活的峰值算进了预算，旧版本不算。新的算法更诚实（旧版本实际用的显存超过你给的比例），但照抄旧参数就会少掉近一半并发。

延迟（只比较两边都有的 turn，20–100 s，3 次重复）：

| 和 0.19.1 相比 | 0.2/s：turn p50 | 0.3/s：turn p50 | 0.3/s：≤15 s |
|---|---:|---:|---:|
| 0.35.0，同样参数 | +0.4 ± 1.2 s | **+4.1 ± 3.5 s** | **−14 ± 11 点** |
| 0.35.0，默认显存比例 | +0.2 ± 0.5 s | +0.6 ± 1.8 s | −2 ± 8 点 |
| 0.35.0 + n-gram，同样参数 | −1.9 ± 3.1 s | −0.1 ± 6.4 s | +5 ± 35 点 |

KV 给够以后，新版本和旧版本一样快，没有更快。调过参数的组合（默认比例、`--max-num-seqs 32`、n-gram）待填。

## 5. 升级清单

1. 同版本跑两次，量出噪声。
2. 比较 `server_facts.txt` 里的 KV tokens，而不是沿用旧的显存比例。
3. 比较行为。差异大时先按 `tool_choice` 拆开看原因（第一条命令）。
4. **不同不等于变差**，用有标注的题判断。`upgrade_gate`（第二条命令）把 KV、错误、行为和标注题合成一个结论：行为变了而没有标注证据，不放行；标注题没有变差，放行并提醒先读差异。
5. 回放同样的到达，比较延迟和错误率。
6. 用 `infra/k8s-vllm/canary` 把 5% 的 turn 给新版本；明显变差时路由器自动停掉它（[router.md](router.md) 第 7 节，只在模拟引擎上演练过）。

```bash
cd backend && .venv/bin/python -m scripts.agent_quality compare old_1.jsonl new_1.jsonl --trace trace.json.gz
```

```bash
cd backend && .venv/bin/python -m scripts.upgrade_gate --old-facts old/server_facts.txt --new-facts new/server_facts.txt --old-answers old_1.jsonl --new-answers new_1.jsonl --cases evaluation/tool_call_cases.v1.json --old-labelled old_cases.jsonl --new-labelled new_cases.jsonl
```

用已有的数据跑这个 gate（参照都是 0.19.1 第一次运行）：

| 候选 | KV | 行为 | 结论 |
|---|---|---|---|
| 0.19.1 再跑一次 | 100% | 工具 100% 相同 | 放行 |
| 0.35.0，同样参数，没有标注题 | **57%** | **75% 相同，没有证据** | 不放行 |
| 0.35.0，同样参数，有标注题 | **57%** | 变了但没有变差：丢 2 题，赢 2 题 | 只因为 KV 不放行 |
| 0.35.0，默认显存比例，有标注题 | **78%** | 同上 | 只因为 KV 不放行 |
| 0.19.1 + n-gram | **87%** | 工具 100% 相同 | 只因为 KV 不放行 |

最后一行说明 gate 的边界：n-gram 是我**故意**用 KV 换 decode 速度，回放证明划算。KV 检查是提醒，不是判决；回放之后可以用 `--min-kv` 有意识地放宽。

## Interview Notes

### Resume bullet

见 [resume_bullets.md](resume_bullets.md)。

### 60-second explanation

> "Before upgrading vLLM by sixteen minor versions I replayed our recorded agent traffic against both. Latency looked like a memory problem: the new version counts CUDA graphs in the budget, so the same flag gave 43 percent less KV cache. The more interesting part was behaviour. I compare decisions, not just speed, and run the old version twice to know the noise. The old one agreed with itself completely, but the new one picked a different tool in a quarter of the forced tool calls. I split the result by tool choice, saw that only 'required' was affected, read both versions, and found that the constraint had changed from a JSON array to the model's native tool-call format. One environment variable switched it back and the difference disappeared. On labelled questions the new behaviour was equally good, so it is not a bug, but it is a change nobody would have seen in a dashboard."

### Deep-dive questions

1. *(L1) structured output 是怎么保证格式的？*
   Answer: 每一步根据语法状态算出允许的 token，把其他 token 的 logit 设成负无穷再采样。模型没有变，只是选择变少了。
2. *(L2) 约束不是只管格式吗，为什么会改变选哪个工具？*
   Answer: 工具名是在格式之后生成的，它的概率以前面所有 token 为条件。前缀从 `[{"name": "` 换成 `<tool_call>\n{"name": "`，条件就变了。两个工具概率接近时，贪心解码会翻转。
3. *(L2) 为什么先把同一个版本跑两次？*
   Answer: 贪心解码在浮点上不是完全确定的。没有噪声基线，就不知道 10% 的文本差异是正常还是退步。
4. *(L3) 怎么证明原因是约束方式，而不是新的 kernel 或 tokenizer？*
   Answer: 只改一个变量：同样的 0.35.0、同样的权重和参数，只关掉 structural tag，`required` 的一致率从 74% 回到 99%，而文本的差异不变。如果是 kernel，文本和工具应该一起变。
5. *(L3) 你会怎么在线上做这种升级？*
   Answer: 离线过门槛，再把 5% 的 turn 导到新版本。路由器用二项检验和同一时间的旧版本比失败率，也比首字节时间，变差就自动停。它看不见“很快但错”，所以离线门槛不能省；最后滚动更新。路由器按 prefix 亲和，新旧副本的 cache 不能共用，所以切换期间命中率会下降。灰度只用模拟引擎演练过，没有真实流量。

### Failure modes

- 只比较文本相似度会漏掉它：总体文本 91% 相同，看起来很好。
- 比较工具如果只用文件名当标签，同名的结果会互相覆盖。我因此差点只看到一行。

### Student TODO

给一个工具的 schema 加上 `strict: true`，预测 0.35.0 上哪些调用会改变，再用 `agent_quality compare` 验证。
