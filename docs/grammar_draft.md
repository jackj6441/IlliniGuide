# 让语法来起草：JSON 里已经确定的 token 不用一个个猜

Status: **Measured, not deployed**（2026-12-27，一块 H200 的 16 GB slice，vLLM 0.35.0，Qwen3-14B-AWQ）。插件在 `kernels/ig_grammar_draft/`，默认关闭。

## English summary

With a JSON schema, much of an answer is decided before the model runs: after `{"CS` only one key may be possible. vLLM 0.35 still produces those tokens one step at a time unless its n-gram drafter happens to guess them. This plugin asks xgrammar which tokens must come next and uses them as the speculative draft. The model still verifies every token.

The idea is not mine. SGLang calls it jump-forward decoding, and vLLM [pull request 74201](https://github.com/vllm-project/vllm/pull/74201) does it for all drafters. This is the smallest version that works with the n-gram drafter, written to find out what it is worth for the requests of this project.

- **JSON answers** (which courses has the student completed?): median 1.0 to 0.83 s for one stream; at 8 streams 20% more tokens per second, against the same server without the plugin.
- **Without free whitespace it doubles:** if the grammar may not choose between `, ` and `,`, everything after a value is decided. Median 1.03 to 0.48 s, and at 8 streams 279 to 422 tokens/s. <!-- ACC_EN -->
- **Forced tool calls:** median −13 to −14%, 8% more tokens per second. **Recorded agent traffic:** 3%. Free text is where the grammar has nothing to say.
- **My first benchmark hid the gain for tools.** Its 40 prompts did not fit in the KV cache, so it timed prefill. I had blamed the token masks, measured them, and found 0.3–0.7% of a step.
- **Asynchronous scheduling, vLLM's default, is the slower choice for the JSON requests** at 8 streams: 1.61 s against 1.22 s without it. The plugin needs it off anyway.
- **Same answers** for 38–40 of 40 requests, which is what two runs of the same server give.

## 1. 问题

结构化输出（structured output）靠**语法**限制每一步能选哪些 token。每生成一个 token 前，xgrammar 算出一张掩码（mask，约 15 万个 token 各一位），不合法的概率置零。

如果 schema 的 key 是固定的，很多位置只剩一个合法的选择。模型照样要为每个 token 跑一步，每步约 20–35 ms，答案却早就定了。

推测解码（speculative decoding）正好能省这些步：先猜几个 token，模型一步验证完。n-gram 只会从 prompt 里抄；语法却**确切知道**接下来必须是什么。

## 2. 做法

```text
一步结束，scheduler 收到新 token
  -> 语法状态机前进
  -> 问 xgrammar：接下来有没有唯一确定的一串？(find_jump_forward_tokens)
       有   -> 用它替换这个请求的 n-gram 草稿
       没有 -> 保留 n-gram 草稿
  -> 下一步之前，把草稿写进 GPU 上的草稿缓冲区
  -> 模型照常验证每个 token
```

两个 hook，因为语法在 scheduler 进程里，草稿在 worker 的 GPU 上：

| Hook | 做什么 |
|---|---|
| `Scheduler.update_draft_token_ids` | 一步之后决定下一份草稿 |
| `GPUModelRunner.prepare_inputs` | 把草稿写进 GPU 缓冲区。少了它，模型验证的仍是旧的 n-gram 草稿 |

**为什么仍要模型验证，不直接写进输出（真正的 “jump-forward”）？** 同一段文字可以有多种切法。语法只知道字符，“`CS 225`” 切成哪几个 token 由它随便选一种，模型平时用的可能是另一种。直接写进去，后文就接在模型没见过的切法后面。当作草稿时，切法不同就被拒绝，最多白猜一次。

**限制**：必须关掉 asynchronous scheduling。它在上一步的 token 出来之前就排好下一步，那时语法还没前进。

## 3. 结果

草稿最长 8 个 token，每种配置起两次服务器，表里是两次的值。每组只用 12 个请求，保证 prompt 都在 KV 缓存里（命中率 84–99%），这样比的才是 decode（为什么要这样，见第 5 节）：

| 请求 | 插件 | 1 路 p50 (ms) | 8 路 p50 (ms) | 8 路 tokens/s | 每步 token 数 |
|---|---|---:|---:|---:|---:|
| JSON：修过哪些课 | 关 | 994 / 994 | 1205 / 1240 | 312 / 309 | 1.82 |
| | **开** | **878 / 875** | 1191 / 1163 | **365 / 368** | **2.39** |
| 强制工具调用 | 关 | 1330 / 1329 | 2218 / 2228 | 205 / 204 | 1.60 |
| | **开** | **1143 / 1142** | **1933 / 1929** | 220 / 221 | 1.74 |
| 录下的 agent 请求 | 关 | 2015 / 2013 | 3283 / 3270 | 171 / 171 | 1.44 |
| | 开 | 1981 / 1979 | 3309 / 3306 | 175 / 175 | 1.48 |

- 开和关的答案逐个相同（36 个请求里 36 个）。
- 用 40 个 JSON 请求再测一次：1 路 1020 → 827 ms，8 路 1221 → 1084 ms，吞吐 301 → 362（+20%）。
- 同一批 40 个 JSON 请求，vLLM 默认的 async scheduling 在 8 路时是 1615 ms，比关掉它（1221 ms）还慢。所以**只能和“关掉 async”比**；和默认配置比，8 路是 −33%，但其中一大半来自关掉 async。

## 4. 去掉随意的空白

JSON 允许 `", "` 也允许 `","`，还允许换行。所以每个值后面，语法都说“有好几种可能”，一次起草只能到这里为止。vLLM 可以关掉这种自由：`--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`。

| 40 个 JSON 请求 | 1 路 p50 (ms) | 8 路 p50 (ms) | 8 路 tokens/s | 每步 token 数 |
|---|---:|---:|---:|---:|
| 自由空白，插件关 | 1039 / 1001 | 1248 / 1193 | 297 / 306 | 1.75 |
| 自由空白，插件开 | 827 / 826 | 1084 / 1084 | 361 / 362 | 2.29 |
| 固定空白，插件关 | 1028 / 1029 | 1144 / 1142 | 279 / 278 | 1.43 |
| **固定空白，插件开** | **484 / 482** | **709 / 707** | **420 / 424** | **2.87** |

- 只去掉空白没有用：输出短了（1,736 对 2,129 个 token），但 n-gram 草稿变得更难猜中，两者抵消。
- 两个一起用，1 路快了一倍多。
- 插件本身不改变答案（40/40 相同），但**换成紧凑格式会**：40 个里只有 26 个判断一致。所以要单独看准确率：

<!-- ACC -->

## 5. 一个猜错的瓶颈，和一个测错的基准

8 路并发时，JSON 请求从 1.0 s 变成 1.2 s，工具调用却从 1.8 s 变成 5.4 s。读代码时我以为找到了原因：开推测解码后，`grammar_bitmask()` 为每个请求**串行**填 9 行掩码（草稿 8 个 + 1），并行填充只在不开推测解码、并且请求超过 128 个时才用。

量了才知道不是。插件 `kernels/ig_step_profile/` 给 scheduler 里和语法有关的每个函数计时（关掉 async，这样各部分可以相加）：

| 请求 | 一步平均 (ms) | 填掩码、推进语法、检查草稿、编译语法，合计占比 |
|---|---:|---:|
| JSON | 34 | 0.4% |
| 工具调用 | 59 | 0.7% |
| agent | 41 | 0.3% |

填一行掩码约 0.01 ms，编译一个工具的语法约 1 ms。串行是真的，但不值得改。

真正的原因是 **prefill**。工具组的 40 个 prompt，每个除去共同前缀还有约 1,350 个 token，合计约 54,000，而这块 slice 的 KV 缓存只有 32,320。基准按固定顺序循环发送，LRU 每次淘汰的正好是马上要用的那个，所以几乎每个请求都重新算一遍 prompt。对得上：8 路时每秒完成约 1.43 个请求，× 1,350 ≈ 1,900 tokens/s，就是日志里的 prompt 吞吐；8 ÷ 1.43 ≈ 5.6 s，就是测到的延迟（Little's law）。

换成 12 个放得进缓存的请求，工具调用 8 路立刻从 5.4 s 降到 2.2 s，和掩码、和推测解码都没有关系（不开推测解码时，40 个请求的 8 路 p50 也是 5.7 s）。

我第一版的结论“对工具调用没有明显好处”就是这样来的：prefill 占了大部分时间，把 13% 的收益盖住了。基准现在会打印命中率 `cached`。

## 6. 面试怎么说

> "Constrained decoding already knows some tokens in advance, so I let the grammar propose them as a speculative draft and the model verify them. With compact JSON it halved the latency of a schema-constrained call; tool calls gained 13%, because their arguments are mostly free text. The idea is known from SGLang and an open vLLM PR; my part was making it work with the n-gram drafter as a plugin and measuring where it pays."

**Why not write the forced tokens straight into the output?** Tokenization: the grammar fixes characters, not tokens. A split the model would not choose changes what follows. As a draft, a wrong split is simply rejected.

**Why does it need synchronous scheduling?** The async scheduler plans step n+1 before it has the token of step n, so the grammar has not moved yet. The upstream pull request refuses to start with async scheduling, too.

**小练习**：给 `test_grammar_draft.py` 加一个测试：两个请求在同一步里，一个用语法草稿，一个保留 n-gram 草稿，确认 `rows_to_write` 不会改到第二个。
