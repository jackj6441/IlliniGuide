# 升级 vLLM：0.19.1 → 0.35.0 前要检查什么

Status: **Partial** — 行为、显存和延迟已测；KV 一样大时的延迟还没有测。部署仍是 0.19.1。

## English summary

I replayed the same recorded agent traffic against vLLM 0.19.1 and 0.35.0 (Qwen3-14B-AWQ, 16 GB H200 slice) before touching the deployment. Same flags, two surprises:

- **Less KV cache, for two reasons.** 19.5k tokens instead of 32.4k on the first start and 25.6k on every later one. On the first start 0.35.0 charges the memory `torch.compile` needed as if every request needed it; the upstream fix, merged hours after the release, removes that part when I apply it. This is 0.94 GiB, a lot on a 16 GB slice; it only happens when compiling needs more memory than the forward pass, and upstream saw no loss with default settings on an H100. The rest fits stricter accounting (0.19.1 used 0.8 GiB more than its budget), which I did not isolate. Near capacity (0.25 sessions/s) turns within 15 s fell by 33 ± 32 points (77 to 44%, 3 repeats) even with a warm cache.
- **Other decisions.** With `tool_choice="required"` the model chose a different tool in 26% of calls and different arguments in 58%, while two runs of the same version agree 100%. Cause: 0.35.0 constrains such calls to the model's own `<tool_call>` format instead of a JSON array. Switching that off (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`) brings the agreement back to 99%.
- **Different, not worse:** on 60 labelled questions both versions choose the right tool 55 times.
- By default 0.35.0 no longer enforces argument schemas for `required`; `--tool-strict-level parameter` does.

The comparison is now a gate, `scripts.upgrade_gate`: it fails on lost KV cache, on errors, on decisions that changed unless labelled questions show they are not worse, on written answers that are empty or unlike the old ones, and, with replays, on a slower median, more failed turns or fewer turns in time.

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

## 4. 显存：少的 KV 里，一半是版本，一半是冷编译

`--gpu-memory-utilization 0.93`，n-gram，`--max-num-seqs 32`，每种启动 3 次，3 次完全相同：

| 引擎 | 编译缓存 | 激活峰值 | KV tokens | 就绪 |
|---|---|---:|---:|---:|
| 0.19.1 | 冷 | – | 32,368 | 95–102 s |
| 0.19.1 | 热 | – | 32,368 | 76–77 s |
| **0.35.0** | **冷** | **1.48 GiB** | **19,456** | 64–66 s |
| 0.35.0 | 热 | 0.25 GiB | 25,600 | 33–35 s |
| 0.35.0 + 上游补丁 | 冷 | 0.25 GiB | 25,600 | 62–64 s |

“冷”只指 vLLM 的编译缓存；权重都已在内存里。数据：[compile_cache_starts.csv](../artifacts/agent_serving/compile_cache_starts.csv)。

**原因一：冷编译。** vLLM 启动时先跑一次假请求，量出激活峰值，剩下的显存给 KV。0.35.0 第一次启动时，`torch.compile` 就在这个测量窗口里，编译用的临时显存被当成“每个请求都要用”。KV 在启动时定死，所以这个进程一辈子少 24%。重启一次就好了，因为编译结果从缓存读。

- 上游已修：[PR 54209](https://github.com/vllm-project/vllm/pull/54209) 在编译结束后把峰值清零。它在 0.35.0 发布当天、晚几个小时合并，所以不在这个版本里。我把它的代码改动打到 0.35.0 上，冷启动就等于热启动。这是因果证据，不只是相关。
- **初学者解释**：量一个房间住几个人够用，结果把搬家那天的纸箱也算进去了，于是以后永远空着那块地方。
- **什么时候会遇到**：只有编译的峰值高于前向的峰值时。这里 `--max-num-seqs 32` 让前向的峰值很小（0.25 GiB），而且 16 GB 的卡只有约 4 GiB 给 KV，所以少 0.94 GiB 就是 24%。上游在 80 GB 的 H100 上，默认参数时冷热没有差别，只有极小的配置少约 1%。
- **账对得上吗**：两份启动日志里，“kept for transient activations” 是 1.48 对 0.64 GiB（热启动时由 torch 的预留增长决定，不是 0.25 的激活峰值），再加上按峰值算的余量（1.11 对 1.0 GiB），合计差 0.95 GiB；KV 少 0.94 GiB。
- **0.19.1 为什么冷热一样**：它的编译短得多（0.9 对 6.4 秒），但内存上的原因我没有查。
- **在集群里的样子**：全新的 Pod 是冷启动，所以自动扩容加出来的副本可能比重启过的老副本少四分之一 KV，而且没有任何报错。清单把 `VLLM_CACHE_ROOT` 放在权重的卷上，但那个卷默认是 `emptyDir`：**只有容器重启能受益，新 Pod 仍是冷的**。要让新 Pod 也受益，得换成节点本地或共享的可写卷，或者把缓存做进镜像。共享可写卷有代价：一个 Pod 写的编译产物会被别的 Pod 加载执行，所以只能在互相信任的 Pod 之间共享。

**原因二：算法变了（来自源码和日志，没有单独做对照）。** 热启动仍少 21%，约 1.03 GiB。0.19.1 要的是 0.93（14.9 GiB），`nvidia-smi` 里进程实际占了 15.7 GiB，因为 CUDA graph 等不在预算里。0.35.0 把它们算进去，并另外留出约 1 GiB 余量。给 0.35.0 指定同样大小的 KV 再比一次，**还没有测**。

**我先前写错过两次**，留在这里，因为面试时更值得讲：

1. 第一版说差别全是新算法造成的，还说“不指定显存比例就好了”。其实那一次恰好是第二次启动，缓存是热的。当时每个配置只启动过一次，顺序和配置混在一起了。
2. 然后我以为是另一个还没合并的 PR（67155），照它改了代码，毫无效果。日志里的一行 “saved AOT compiled function” 说明走的是另一条编译路径，那段代码根本没执行。

延迟，和同样用 n-gram、`--max-num-seqs 32` 的 0.19.1 配对相减（稳态，每档 300 s，3 次重复）。显存比例不同：0.19.1 是 0.93，0.35.0 是它的默认值；两次回放的 KV 和上面 0.93 的启动一样大：

| 0.35.0 | 0.2/s：p50，≤15 s | 0.25/s：p95，≤15 s | 0.3/s：p50，≤15 s |
|---|---|---|---|
| 冷启动，KV 19,456 | **+0.8 ± 0.5 s**，−2 ± 5 点 | **+26.6 ± 11.1 s**，−49 ± 49 点 | **+22.6 ± 13.2 s**，**−24 ± 9 点** |
| 热启动，KV 25,600 | +0.5 ± 0.9 s，−1 ± 4 点 | **+13.4 ± 7.8 s**，**−33 ± 32 点** | **+12.4 ± 6.7 s**，**−21 ± 9 点** |

- 负载低时两个版本差不多；接近满载时，0.35.0 先开始排队和抢占。这符合“KV 少”的解释，但还不能排除引擎本身的差别，所以要做上面那次 KV 相同的回放。完整表格：[upgrade_steady.md](../artifacts/agent_serving/upgrade_steady.md)。
- 0.35.0 每次调用的 prefill 在每一档都多 0.06–0.27 s，这也可能是 KV 少、命中率低的结果。
- **接受率不能跨版本比**：0.19.1 是 38%，0.35.0 是 14%。旧版本找不到重复的片段就不草拟；新版本在 GPU 上给每个请求都草拟 4 个，没找到就用最后一个 token 填充。分母不同。

**结论：部署留在 0.19.1。**

## 5. 升级清单

1. 同版本跑两次，量出噪声。
2. **启动两次**，比较两次的 KV tokens（`server_facts.txt`）。只启动一次会把冷编译当成版本差异；而如果部署里每个新 Pod 都是冷的，它们实际得到的是**第一次**的值，判断要用那个值。
3. 比较行为。差异大时先按 `tool_choice` 拆开看原因（第一条命令）。
4. **不同不等于变差**，用有标注的题判断。`upgrade_gate`（第二条命令）把 KV、错误、行为和标注题合成一个结论：行为变了而没有标注证据，不放行；标注题没有变差，放行并提醒先读差异。文字答案和旧版本的相似度低于 0.9，或者空答案变多，也不放行：工具全对、文字全是 `!!!!` 的版本曾经能通过；0.35.0 实测是 0.976。标注题“答对”指工具对，搜索时过滤条件也要对。
5. 回放同样的到达，把两份 `summary.json` 也交给 gate：它看 p50、失败的 turn 和 15 秒内的比例。只看 p50 不行，失败的 turn 不在 p50 里：丢掉一半 turn 的版本反而显得更快。
6. 用 `infra/k8s-vllm/canary` 把 5% 的 turn 给新版本；明显变差时路由器自动停掉它（[router.md](router.md) 第 7 节，只在模拟引擎上演练过）。等 `router_canary_passed` 变成 1 再继续。

```bash
cd backend && .venv/bin/python -m scripts.agent_quality compare old_1.jsonl new_1.jsonl --trace trace.json.gz
```

```bash
cd backend && .venv/bin/python -m scripts.upgrade_gate --old-facts old/server_facts.txt --new-facts new/server_facts.txt --old-answers old_1.jsonl --new-answers new_1.jsonl --cases evaluation/tool_call_cases.v1.json --old-labelled old_cases.jsonl --new-labelled new_cases.jsonl --old-replay old/summary.json --new-replay new/summary.json
```

用已有的数据跑这个 gate（参照都是 0.19.1 第一次运行；当时的 gate 只看工具名，还不看过滤条件和回放）：

| 候选 | KV | 行为 | 结论 |
|---|---|---|---|
| 0.19.1 再跑一次 | 100% | 工具 100% 相同 | 放行 |
| 0.35.0，同样参数，没有标注题 | **57%** | **75% 相同，没有证据** | 不放行 |
| 0.35.0，同样参数，有标注题 | **57%** | 变了但没有变差：丢 2 题，赢 2 题 | 只因为 KV 不放行 |
| 0.35.0，默认显存比例，有标注题 | **78%** | 同上 | 只因为 KV 不放行 |
| 0.19.1 + n-gram | **87%** | 工具 100% 相同 | 只因为 KV 不放行 |

最后一行说明 gate 的边界：n-gram 是我**故意**用 KV 换 decode 速度，回放证明划算。KV 检查是提醒，不是判决；回放之后可以用 `--min-kv` 有意识地放宽。

这些 0.35.0 的数据都来自冷启动，默认显存比例那一行除外（它恰好是热的）。所以 57% 和 78% 的差别不是显存比例造成的，见第 4 节。gate 现在会在新版本刚编译过时提示再启动一次。

## Interview Notes

### Resume bullet

见 [resume_bullets.md](resume_bullets.md)。

### 60-second explanation

> "Before upgrading vLLM by sixteen minor versions I replayed our recorded agent traffic against both. The same flags gave 40 percent less KV cache on the first start but only 21 percent less on the second. The first start compiles inside the memory profiling window, so on this small GPU vLLM reserves the compiler's memory for the life of the process. The fix was merged hours after the release; I applied it to prove the cause. The more interesting part was behaviour. I compare decisions, not just speed, and run the old version twice to know the noise. The old one agreed with itself completely, but the new one picked a different tool in a quarter of the forced tool calls. I split the result by tool choice, saw that only 'required' was affected, read both versions, and found that the constraint had changed from a JSON array to the model's native tool-call format. One environment variable switched it back and the difference disappeared. On labelled questions the new behaviour was equally good, so it is not a bug, but it is a change nobody would have seen in a dashboard."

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

6. *(L3) 新副本比老副本慢，配置完全一样，怎么查？*
   Answer: 先比启动日志里的 `GPU KV cache size`。0.35.0 上，全新的 Pod 冷编译，KV 少 24%，忙的时候先排队；重启后又好了，所以很容易误判成“偶发”。只有编译峰值高于前向峰值时才会这样，大卡上默认参数多半看不到。修法：编译缓存放进持久卷或镜像，或者直接用 `--kv-cache-memory` 指定大小，再对 KV 偏小的副本告警。
7. *(L3) 怎么证明是编译造成的，而不是“第一次启动总是不一样”？*
   Answer: 三步。交替启动冷和热各 3 次，结果完全重复；日志里 vLLM 给临时显存留了 1.48 对 0.64 GiB，加上余量，和少掉的 0.94 GiB KV 对得上；最后只打上“编译后清零峰值”的补丁，冷启动就和热启动一样。

8. *(L3) 0.35.0 在接近满载时更慢，是因为 KV 少，还是引擎本身慢？*
   Answer: "I can't separate the two yet, and I say so. The pattern fits the smaller cache: at low load the versions are close, and near capacity the new one starts to queue and preempt first. Between a cold and a warm start of the same version, only the cache differs, and the smaller one was slower on average, though three repeats are too few to be sure. To settle it I would give 0.35.0 the same KV size with `--kv-cache-memory-bytes` and replay the same arrivals. If the gap closes, it was the memory."

### Failure modes

- 只比较文本相似度会漏掉它：总体文本 91% 相同，看起来很好。
- 比较工具如果只用文件名当标签，同名的结果会互相覆盖。我因此差点只看到一行。

### Student TODO

给一个工具的 schema 加上 `strict: true`，预测 0.35.0 上哪些调用会改变，再用 `agent_quality compare` 验证。
