# LLM + 工具：让自托管模型理解问题，事实仍由代码给出

Status: Partial（代码和测试已完成；质量对比见第 5 节；公网站点**没有**使用，它仍是 `evidence_only`）

## 1. 为什么做

规则引擎的七轮盲测停在 3.06/5（[advisor_engine.md](advisor_engine.md) 第 7 节）。
失分主要是理解：忘记前文目标、把问题套进最近的模板、不能综合几个条件给判断。
这些是 LLM 擅长的；而记住课号、GPA、先修课是 LLM 不擅长的。所以各做各的：

| 工作 | 谁做 |
|---|---|
| 看懂整段对话、决定查什么、组织语言、给出取舍 | vLLM 上的 LLM |
| 课程事实、先修判断、排课、筛选 | 现有确定性代码（工具） |
| 发出前检查事实 | `grounding.py` |
| LLM 出错或服务不可用时的回答 | 规则引擎 |

## 2. 一次请求

```text
question + history + previous answers
  -> rules engine draft            (~10 ms, also the fallback)
  -> prefetch facts of the courses named
  -> LLM --tool call--> Toolbox --text--> LLM ... (at most 4 rounds)
  -> grounding check -> ok: show
                     -> wrong: say what is wrong, one rewrite, check again
                     -> still wrong: show the rules engine's answer
```

| 文件 | 负责什么 |
|---|---|
| `services/agent/toolbox.py` | 6 个工具：参数用 Pydantic 定义，返回短文本，参数错误也返回文本让模型重试 |
| `services/agent/loop.py` | 提示词、工具循环、重写一次、放弃 |
| `services/agent/grounding.py` | 可以精确检查的说法：课号、课名、GPA、先修关系、“你现在能上” |
| `services/llm/vllm_backend.py` 的 `chat()` | OpenAI 格式的 function calling |

开关：`LLM_TOOLS=true`（默认关）、`LLM_THINKING`、`LLM_TOOLS_DRAFT`。
vLLM 要加 `--enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3`。

## 3. 关键取舍

- **答案先检查再显示，所以没有逐字 streaming。** 流式输出的错误数字收不回来。代价是 TTFT 等于整个回答的时间。
- **工具只读内存目录，不占数据库连接。** 模型要想几秒，连接池只有 15 个。
- **预取事实。** 第一次试跑时，8B 模型看到草稿就不查资料，把 ECE 313（概率）写成 “Digital Systems”。把资料先放进提示词，省一轮调用，也减少编造。
- **校验器只管能精确判断的说法。** “这门课对机器人很重要”这类观点不检查。
- **上一轮回答由浏览器带回来。** 服务器仍然无状态。用户能伪造它，但只影响自己的对话。

## 4. Prefill 与 KV cache

工具循环会把同一段前缀反复发给模型：系统提示和工具定义每个请求都一样，每多一轮只在末尾追加。
这正是 vLLM prefix caching 的适用场景：只有新追加的 token 需要 prefill。
因此最后一轮用 `tool_choice: "none"`，而不是删掉工具定义；删掉会改变前缀，让缓存全部失效。

## 5. 结果

<!-- RESULTS -->

## 6. 开发中发现的问题

| 现象 | 根因 | 处理 |
|---|---|---|
| 四个并发请求停住约一分钟，看起来像死锁 | `faulthandler` 的线程栈显示：都在等第一次 `import transformers`，它要在网络盘上逐个检查文件 | 评测改用本地盘上的 ONNX embedding，和公网版同一条路径 |
| 搜索为空时，模型编出 “CS 361 数据科学” 之类的课 | 空结果没给它任何可用的事实 | 工具自动去掉一个过滤条件，并说明去掉了哪个 |
| “500 级 CS 课里 GPA 低于 3.5 的”答成没有 | 模型把 `about` 填成 “computer science”，被当成主题过滤 | 不含主题的词忽略 |
| 说了不要 signals，仍推荐信号处理课 | 工具没有表达“不要”的参数 | 加 `avoid` |
| 重写时换一个课号继续编 | 只告诉它错了，没给正确事实 | 检查失败时附上那些课的真实资料 |

共同点：先问“模型为什么会这么做”，多数时候答案在工具的接口上，不在提示词里。

## 7. Interview notes

### 60-second explanation

"My rules engine was accurate but plateaued at about 3 out of 5 in blind tests, because it could not
follow a conversation. So I put a self-hosted Qwen3-14B on vLLM in front of the same deterministic
functions, using OpenAI-style tool calling. The model decides what to look up and how to explain it;
prerequisites, grades and planning still come from code. Every answer passes a grounding check before
the student sees it. If the check fails twice, or the GPU is down, the rules engine's answer is shown."

### Level 1

1. What is tool calling?
   Answer: The model outputs a function name and JSON arguments instead of text. My code runs the function and
   sends the result back as a new message. The model never runs anything itself.
2. Why not put the whole catalog in the prompt?
   Answer: 366 courses with descriptions are far beyond the 12k-token context I can afford on this GPU slice,
   and every token of prefill costs time and KV cache.

### Level 2

3. Why does the rules engine still run first?
   Answer: It takes about 10 ms, gives the model a factual draft, and is the fallback if anything fails.
4. How do you stop hallucinated facts?
   Answer: Three layers: facts are looked up before the first model call, the first round must call a tool, and
   the answer is checked against the catalog. The check covers ids, titles, GPAs, prerequisites and
   eligibility. It cannot check opinions, and wrong reasoning over correct facts still gets through.
5. Why no token streaming?
   Answer: A wrong number that has been streamed can't be taken back. I traded TTFT for correctness.

### Level 3

6. What do extra tool rounds cost on the GPU?
   Answer: Each round appends to the same prefix, so with prefix caching only the new tokens are prefilled.
   That is why the last round keeps the tool definitions and sets `tool_choice` to `none`: removing them
   would change the prefix and lose the cache.
7. How many users can this slice serve?
   Answer: With the 14B AWQ weights loaded, vLLM reported 24,304 tokens of KV cache, 1.98 requests at the full
   12,288-token context. Real requests are shorter and share the prefix, so 6 in parallel fit. Beyond that
   requests queue or are preempted; the next step is a smaller model or a second replica.
8. How do you know the judges are fair?
   Answer: Pairs are blind and the A/B order is random per conversation, with a held-out set I didn't read.
   The judges are still LLMs, so I report it as LLM-judged, not as user satisfaction.

### Tradeoffs and failure modes

- 秒级延迟换更好的理解；规则引擎是毫秒级。
- 服务器不保存对话，用户可以伪造“上一轮回答”，但只影响自己。
- 校验器有误报：开发中见过取整后的 GPA 和对比句被误拒。误报的代价是多一次重写或退回规则引擎，不会显示错误。
- 校验器有漏报：推理错误，例如在事实都对的情况下选错课，它看不出来。

## 8. Student TODO

给 `grounding.py` 加一条检查：回答里写的学分必须和目录一致。
提示：仿照 `_wrong_gpas`，从 `CourseFacts.credits`（最小值，最大值）取事实；先写两个应该通过的句子，再写一个应该被拒的。
