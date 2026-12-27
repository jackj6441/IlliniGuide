# 让语法来起草：JSON 里已经确定的 token 不用一个个猜

Status: **Measured, not deployed**（2026-12-27，一块 H200 的 16 GB slice，vLLM 0.35.0，Qwen3-14B-AWQ）。插件在 `kernels/ig_grammar_draft/`，默认关闭。

## English summary

With a JSON schema, much of an answer is decided before the model runs: after `{"CS` only one key may be possible. vLLM 0.35 still produces those tokens one step at a time unless its n-gram drafter happens to guess them. This plugin asks xgrammar which tokens must come next and uses them as the speculative draft. The model still verifies every token.

The idea is not mine. SGLang calls it jump-forward decoding, and vLLM [pull request 74201](https://github.com/vllm-project/vllm/pull/74201) does it for all drafters. This is the smallest version that works with the n-gram drafter, written to find out what it is worth for the requests of this project.

- **JSON answers** (which courses has the student completed?): median 1.0 to 0.83 s for one stream; at 8 streams 20% more tokens per second, against the same server without the plugin.
- **With a fixed layout as well, it takes half the time and the answers stay right.** If the grammar also decides where the spaces go, everything after a value is known. On 80 labelled messages: 0.83 to 0.39 s for one stream and 1.38 to 0.61 s at 8, against vLLM's defaults, with 77 of 80 right in every setup. At 8 streams about half of that comes from turning asynchronous scheduling off.
- **The obvious fixed layout is wrong.** vLLM's own switch (`disable_any_whitespace`) forces compact JSON. It looked twice as fast too, until I scored the answers: 49 of 80 right instead of 77. One space after `:` and `,`, which is how the model writes JSON by itself, costs nothing. The cause is one token: with the space forbidden, the model picks `"c`, a quote and a letter in one, and has then already said "completed". Banning that token alone brings compact JSON back to 77.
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

## 4. 固定空白：快一倍，但格式要选对

JSON 允许 `", "` 也允许 `","`，还允许换行。所以每个值后面，语法都说“有好几种可能”，一次起草只能到这里为止。空白也定死之后，除了状态词，整个答案都是确定的。

vLLM 自带一个开关：`--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'`。它写的是紧凑格式（`{"CS 225":"completed","CS 233":"not_taken"}`）。40 个请求上，加插件后 1 路 p50 从 1.03 s 降到 0.48 s，看起来已经成功了。

**然后我测了准确率。** 同一个服务器（插件都开着），三组有标注的题，只换格式（最后一列是第二组的 1 路 p50）：

| 格式 | 开发题 80 条 | 留出题 80 条 | 对话 60 段 | p50 (ms) |
|---|---:|---:|---:|---:|
| 自由空白 | 73 | 77 | 57 | 576 |
| **一行，`: ` 和 `, `** | **73** | **77** | **57** | **403** |
| 分行，缩进两格 | 73 | 77 | 55 | 472 |
| 紧凑 | 50 | 49 | 29 | 454 |

紧凑格式把没修的课说成修过（留出题上 30 门，自由空白时 2 门）。语法只保证格式合法，不保证答案对；而每一条紧凑的答案都是合法 JSON，不看标注就发现不了。

### 为什么紧凑格式会答错

逐个 token 看 80 条留出题的 278 个判断（不开推测解码，结果一样是 49/80，所以和起草无关）：

| 紧凑格式里状态词的写法 | 判断数 | 判错 |
|---|---:|---:|
| `":` → `"c` → `om…` | 82 | **29** |
| 其他切法，例如 `":"` → `not`，或 `":` → `"` → `completed` | 196 | 1 |

1. 模型习惯在 `":` 后面接 ` "`（空格和引号是一个 token）。紧凑语法不许有空格，这个 token 被掩掉。
2. 剩下以引号开头的 token 里，词表正好有 `"c`，引号和字母连在一起。而 `"n`、`"t` 都没有。
3. 于是模型在“引号”和“引号加 c”之间选，而不是在“修过”和“没修过”之间选。选了 `"c`，语法就只允许 completed。在一个判错的例子里，`"c` 的概率是 88%。

**因果验证**：其他都不变，只用 `logit_bias` 禁掉 `"c` 这一个 token：

| 紧凑格式 | 留出题 80 条 | 对话 60 段 |
|---|---:|---:|
| 原样 | 49 | 29 |
| 禁掉 `"c` | **77** | **55** |

这类问题叫 token misalignment，[DOMINO 论文](https://arxiv.org/abs/2403.06988)（Beurer-Kellner 等，2024）早已指出它会降低准确率。这里做的是在自己的请求里定位到那个 token。

中途走错过一次。第一次追踪时，我把修过的课都排在前面，模型几乎全对，差点得出“推测解码改变了答案”，也就是 vLLM 有 bug 的结论。换回原文顺序，并在不开推测解码的服务器上跑同一套题，才排除了它。**复现问题时，输入要和出错时完全一样。** 现在的脚本 `backend/scripts/json_layout_trace.py` 直接走评测的同一条调用路径，`--ban 96946` 就是上面的验证（278 个判断里错误从 30 个降到 2 个）。

所以用带空格的那种。做法是给每个请求发一个正则表达式，而不是 JSON schema（`backend/scripts/course_history_eval.py --layout spaced`），服务器不用改设置。

提速来自哪里？80 条留出题，每种服务器起两次，每一格都答对 77 条：

| 服务器 | 自由空白，1 路 p50 | 固定空格，1 路 p50 | 自由空白，8 路 p50 | 固定空格，8 路 p50 |
|---|---:|---:|---:|---:|
| vLLM 默认 | 834 / 833 | 832 / 833 | 1380 / 1381 | 1377 / 1377 |
| 关掉 async scheduling | 823 / 823 | 826 / 826 | 980 / 982 | 963 / 962 |
| 再加插件 | 568 / 570 | **392 / 392** | 749 / 751 | **609 / 609** |

- **只改格式没有用，插件加格式才有用。** 位置确定了，还要有人去起草。
- 和默认设置比，1 路 −53%，8 路 −56%。8 路的差距里约一半（1380 → 980）来自关掉 async，不是插件的功劳。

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

> "Constrained decoding already knows some tokens in advance, so I let the grammar propose them as a speculative draft and the model verify them. With the white space fixed as well, a schema-constrained call takes half the time, 0.83 to 0.39 seconds, with the same 77 of 80 labelled answers right. Tool calls gained 13%, because their arguments are mostly free text. The idea is known from SGLang and an open vLLM PR; my part was making it work with the n-gram drafter as a plugin and measuring where it pays."

**What went wrong on the way?** vLLM's own switch for fixed white space forces compact JSON. It was as fast as I had hoped, and 28 more of 80 answers were wrong. Every one of them was valid JSON, so only labelled data could show it. I traced it to one token. The grammar forbade the space the model wanted, the closest token left was `"c`, and after that "completed" was the only legal answer. Banning that token alone brought accuracy from 49 back to 77 of 80. This is known as token misalignment (DOMINO, 2024).

**Why not write the forced tokens straight into the output?** Tokenization: the grammar fixes characters, not tokens. A split the model would not choose changes what follows. As a draft, a wrong split is simply rejected.

**Why does it need synchronous scheduling?** The async scheduler plans step n+1 before it has the token of step n, so the grammar has not moved yet. The upstream pull request refuses to start with async scheduling, too.

**小练习**：给 `test_grammar_draft.py` 加一个测试：两个请求在同一步里，一个用语法草稿，一个保留 n-gram 草稿，确认 `rows_to_write` 不会改到第二个。
