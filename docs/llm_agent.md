# LLM + 工具：让自托管模型理解问题，事实仍由代码给出

Status: Implemented（在 ICRN 的 vLLM 上跑过并评测；默认关闭；公网站点**没有**使用，它仍是 `evidence_only`）

## English summary

A self-hosted LLM (Qwen3-14B-AWQ on vLLM) understands the question and explains the answer; course facts come only from typed tools, and plans and lists stay with a deterministic rules engine.

- **Result:** on 63 unseen questions blind LLM judges gave 2.71 of 5, against 2.44 for the rules engine alone (95% interval of the gain: 0.04 to 0.53).
- **Safety:** course codes and numbers in an answer are checked against the tool results. If the check or the model fails, the rules engine's answer is shown.
- **Limits:** the judges are LLMs, not students or advisors. It is off by default, and the public site does not use it.

## 1. 为什么做

规则引擎的七轮盲测停在 3.06/5（[advisor_engine.md](advisor_engine.md) 第 7 节）。
失分主要是理解：忘记前文目标、把问题套进最近的模板、不能综合几个条件给判断。
这些是 LLM 擅长的；而记住课号、GPA、先修课是 LLM 不擅长的。所以各做各的：

| 工作 | 谁做 |
|---|---|
| 解释课程内容、比较两门课、二选一、回答引擎没看懂的问题 | vLLM 上的 LLM |
| 把中文提问译给引擎、把引擎的回答译回中文 | vLLM 上的 LLM，课号和数字逐个核对 |
| 排课、筛选、排序、统计、能不能上 | 规则引擎直接回答，不经过 LLM |
| LLM 需要的课程事实 | 同一套确定性代码，包装成工具 |
| 发出前检查事实 | `grounding.py` |
| LLM 出错或服务不可用时的回答 | 规则引擎 |

## 2. 一次请求

```text
question (Chinese: translated to English first, ids and numbers checked)
  -> rules engine answer and the kind of question
  -> plan / list / count / eligibility: show it (translated back if needed), done
  -> meaning, comparison, choice, not understood:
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
| `services/agent/translate.py` | 中英互译；课号、数字有任何不同就弃用译文 |
| `services/llm/vllm_backend.py` 的 `chat()` | OpenAI 格式的 function calling |

开关：`LLM_TOOLS=true`（默认关）、`LLM_TOOLS_ALL`（所有问题都交给 LLM，用来做对照）、`LLM_THINKING`、`LLM_TOOLS_DRAFT`。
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

评分：LLM 评委盲评，每段对话随机标 A/B，1–5 分，5 = 不比拿到同样数据的 ChatGPT 差。
模型 Qwen3-14B-AWQ，vLLM 0.19.1，16 GiB H200 MIG 切片，不开 thinking。

| 题目 | 系统 | 规则引擎 | 对比系统 |
|---|---|---|---|
| 开发集 126 轮，每轮 1 位评委 | 全部交给 LLM + 工具 | **3.67** | 3.44 |
| 留出题 63 轮，每轮 2 位评委 | 按问题分流 | 2.44 | **2.71** |

| 题目 | 按问题分流 | 全部交给 LLM + 工具 |
|---|---|---|
| 留出题 63 轮，每轮 2 位评委（另一批） | 2.75 | 2.95 |

- 留出题的差值是 +0.27，按对话重采样的 95% 区间是 0.04 到 0.53。只看答案不同的 22 轮：2.02 → 2.75。
- **规则引擎很可能过拟合了开发集**：看过的题 3.67，没看过的 2.44。两套题的难度也可能不同，所以这是推测，不是证明。[advisor_engine.md](advisor_engine.md) 里第 7 轮的 3.06 也是在修复之前测的新题；同一套题在修复后升到 3.67，新题没有得到同样的好处。
- 离 ChatGPT 水平（5 分）仍然很远。
- 分流规则是看了开发集结果后定的，所以开发集上的数字不能证明分流有效，只有留出题可以。
- 分流和全部交给 LLM 分不出高下：差值 +0.20，95% 区间 −0.30 到 0.73。开发集上“计算类问题引擎更好”的结论没有在留出题上得到证实。默认仍用分流，理由是延迟（中位 0.2 s 对 10 s），不是质量。
- 两种 LLM 方案共同的失分点：否定条件（“不要半导体”变成搜半导体）、没修的课当成已修、CS 340 不能代替 CS 341 这类间接后果。
- 这套留出题已经看过结果，下次改进必须出新题。

原始回答和逐轮评分：`artifacts/advisor_eval/20261223-llm-tools/`。

服务指标（同一个 vLLM 进程，包含开发时的全部请求）：

| 指标 | 值 |
|---|---|
| prompt token 命中 prefix cache | 76.6%（2.04M / 2.66M） |
| KV cache | 24,304 token，抢占 0 次（客户端并发最多 8） |
| 延迟，全部交给 LLM，并发 6 | p50 10.0 s，p95 21.2 s |
| 延迟，分流版，并发 4 | p50 0.2 s（多数问题不用 LLM），最长 14.4 s |
| 开 thinking | 40 轮跑了 5 分多钟仍未完成，6 次超过 120 s；放弃 |
| 检查不通过而退回规则引擎，全部交给 LLM，开发集 | 1/126 |

## 6. 开发中发现的问题

| 现象 | 根因 | 处理 |
|---|---|---|
| 四个并发请求停住约一分钟，看起来像死锁 | `faulthandler` 的线程栈显示：都在等第一次 `import transformers`，它要在网络盘上逐个检查文件 | 评测改用本地盘上的 ONNX embedding，和公网版同一条路径 |
| 搜索为空时，模型编出 “CS 361 数据科学” 之类的课 | 空结果没给它任何可用的事实 | 工具自动去掉一个过滤条件，并说明去掉了哪个 |
| “500 级 CS 课里 GPA 低于 3.5 的”答成没有 | 模型把 `about` 填成 “computer science”，被当成主题过滤 | 不含主题的词忽略 |
| 说了不要 signals，仍推荐信号处理课 | 工具没有表达“不要”的参数 | 加 `avoid` |
| 重写时换一个课号继续编 | 只告诉它错了，没给正确事实 | 检查失败时附上那些课的真实资料 |
| 没人说不要，搜索却带着 `avoid="signal processing"`，相关课程被悄悄滤掉 | 从压测用的 trace 里看到：53 次搜索有 12 次照抄了 schema 里的示例，几乎都发生在带草稿的请求上 | 见下 |

共同点：先问“模型为什么会这么做”，多数时候答案在工具的接口上，不在提示词里。最后一行是例外，值得细说：

1. 第一个想法是删掉示例。在 60 道新题上它反而更差：学生真的说过的限制只保留了 6/10（原来 9/10），所以撤回。
2. 那 60 道题也没有重现问题（1/21），因为题里没带规则引擎的草稿，而生产请求都带。补上草稿后，乱填变成 5/21。**测试请求必须和生产请求长得一样。**
3. 又试了三种措辞，乱填仍是 4–5/21；没有示例时，模型会编别的词（“math”“databases”）。
4. 用代码检查：学生在提到这个话题的那一句（或紧接的一句）里有没有拒绝的意思。
5. **但这个检查本身也不可靠。** 开发用的 60 道题上看起来完美；另外 80 句由没看过代码的人写的盲测（`backend/evaluation/avoid_filter_cases.v1.json`）只对 56 句（旧规则 50 句）。所以最后改的是**出错的后果**：确定时才过滤，并告诉模型隐藏了几门；不确定时不过滤，只给相关课程加标记，由模型结合原话决定。

| 60 道题，带草稿 | 乱填 `avoid` | 学生提出的限制被保留 | 过滤条件全对的搜索 |
|---|---:|---:|---:|
| 模型原样输出 | 5/21 | 10/10 | 33/39 |
| 加上检查 | 0/21 | 10/10 | 37/39 |

规则在看过两道误删的题后改过一次，所以这是开发集上的数字。在录下的真实格式请求里，它去掉了 12 次照抄中的 8 次；剩下 4 次是学生在对话别处说过否定的话，规则分辨不了。工具：`backend/scripts/tool_call_eval.py`。

## 7. Interview notes

### 60-second explanation

"My rules engine was accurate but plateaued at about 3 out of 5 in blind tests. I put a self-hosted
Qwen3-14B on vLLM in front of the same functions with tool calling, and a blind A/B showed it was
no better on the questions I had tuned the rules on. So I route by question type: the engine computes
plans and lists in milliseconds; the model explains, compares and translates. On unseen questions routing
raised the score from 2.44 to 2.71, which is significant but still far from ChatGPT level. Every model answer passes a
grounding check before the student sees it. If the check fails twice, or the GPU is down, the rules engine's answer is shown."

### Resume bullet

Built a tool-calling advisor on self-hosted vLLM (Qwen3-14B-AWQ, 16 GB H200 slice) with a catalog grounding
check and rules-engine fallback; raised blind held-out scores from 2.44 to 2.71 of 5 and reached a 77% prefix-cache hit rate.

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
   Answer: For answers the model writes, three layers: facts are looked up before the first model call, the first round must call a tool, and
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
   Answer: I have not load-tested it. With the 14B AWQ weights loaded, vLLM reported 24,304 tokens of KV cache, 1.98 requests at the full
   12,288-token context. Real requests are shorter and share the prefix, so 8 in parallel ran without preemption. Beyond that
   I expect queueing; the next step is a smaller model or a second replica.
8. How do you know the result is real?
   Answer: Pairs are blind and the A/B order is random per conversation, with a held-out set I didn't read.
   It suggested my rules had overfitted: 3.67 on
   seen questions, 2.44 on unseen ones, though the two sets may differ in difficulty. The judges are still LLMs, so I report it as LLM-judged, not as user satisfaction.

### Tradeoffs and failure modes

- 秒级延迟换更好的理解；规则引擎是毫秒级。
- 服务器不保存对话，用户可以伪造“上一轮回答”，但只影响自己。
- 校验器有误报：开发中见过取整后的 GPA 和对比句被误拒。误报的代价是多一次重写或退回规则引擎，不会显示错误。
- 校验器有漏报：推理错误，例如在事实都对的情况下选错课，它看不出来。

## 8. Student TODO

给 `grounding.py` 加一条检查：回答里写的学分必须和目录一致。
提示：仿照 `_wrong_gpas`，从 `CourseFacts.credits`（最小值，最大值）取事实；先写两个应该通过的句子，再写一个应该被拒的。
