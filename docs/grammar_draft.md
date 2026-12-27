# 让语法来起草：JSON 里已经确定的 token 不用一个个猜

Status: **Measured, not deployed**（2026-12-27，一块 H200 的 16 GB slice，vLLM 0.35.0，Qwen3-14B-AWQ）。插件在 `kernels/ig_grammar_draft/`，默认关闭。

## English summary

With a JSON schema, much of an answer is decided before the model runs: after `{"CS` only one key may be possible. vLLM 0.35 still produces those tokens one step at a time unless its n-gram drafter happens to guess them. This plugin asks xgrammar which tokens must come next and uses them as the speculative draft. The model still verifies every token.

The idea is not mine. SGLang calls it jump-forward decoding, and vLLM [pull request 74201](https://github.com/vllm-project/vllm/pull/74201) does it for all drafters. This is the smallest version that works with the n-gram drafter, written to find out what it is worth for the requests of this project.

- **JSON answers** (which courses has the student completed?): median 1.0 s to 0.83 s for one stream. At 8 streams 1.22 to 1.08 s, and 20% more tokens per second, against the same server without the plugin.
- **Asynchronous scheduling, vLLM's default, is the slower choice for these requests** at 8 streams: 1.61 s against 1.22 s without it. The plugin needs it off anyway.
- **Forced tool calls and recorded agent traffic: no gain worth having** (3–4% for one stream, within 3% at 8). Tool arguments are mostly free text, and the n-gram drafter already copies the rest from the prompt.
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

三组请求各 40 个，草稿最长 8 个 token，每种配置起两次服务器，表里是两次的值：

| 请求 | 配置 | 1 路 p50 (ms) | 8 路 p50 (ms) | 8 路 tokens/s | 每步 token 数 |
|---|---|---:|---:|---:|---:|
| JSON：修过哪些课 | 默认（async） | 1009 / 1004 | 1620 / 1611 | 230 / 231 | 1.75 |
| | 关掉 async | 1039 / 1001 | 1248 / 1193 | 297 / 306 | 1.75 |
| | **加插件** | **827 / 826** | **1084 / 1084** | **361 / 362** | **2.29** |
| 强制工具调用 | 默认 | 1808 / 1809 | 5735 / 5557 | 84 / 83 | 1.61 |
| | 关掉 async | 1812 / 1820 | 5485 / 5413 | 85 / 86 | 1.61 |
| | 加插件 | 1754 / 1737 | 5411 / 5437 | 86 / 86 | 1.72 |
| 录下的 agent 请求 | 默认 | 1587 / 1586 | 2771 / 2812 | 167 / 165 | 1.41 |
| | 关掉 async | 1646 / 1589 | 2789 / 2805 | 167 / 168 | 1.40 |
| | 加插件 | 1549 / 1530 | 2706 / 2729 | 170 / 168 | 1.46 |

怎么读：

- **只和“关掉 async”比**，才是插件本身的作用：JSON 1 路 −19%，8 路 −11%，吞吐 +20%。和默认配置比会更好看（8 路 −33%），但其中一大半来自关掉 async。
- **工具调用没有明显好处。** 工具名和 key 只占开头几个 token，参数值是自由文本，语法帮不上。
- 每步 token 数从 1.75 到 2.29，是省下时间的直接来源。

<!-- FIXED -->

<!-- MASK -->
## 6. 面试怎么说

> "Constrained decoding already knows some tokens in advance, so I let the grammar propose them as a speculative draft and the model verify them. It cut JSON latency by 19% for one stream, and did nothing for tool calls, because their arguments are free text. The idea is known from SGLang and an open vLLM PR; my part was making it work with the n-gram drafter as a plugin and measuring where it pays."

**Why not write the forced tokens straight into the output?** Tokenization: the grammar fixes characters, not tokens. A split the model would not choose changes what follows. As a draft, a wrong split is simply rejected.

**Why does it need synchronous scheduling?** The async scheduler plans step n+1 before it has the token of step n, so the grammar has not moved yet. The upstream pull request refuses to start with async scheduling, too.

**小练习**：给 `test_grammar_draft.py` 加一个测试：两个请求在同一步里，一个用语法草稿，一个保留 n-gram 草稿，确认 `rows_to_write` 不会改到第二个。
