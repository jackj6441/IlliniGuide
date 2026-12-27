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
  -> which of the courses mentioned so far are completed (JSON schema, one short call)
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
| `services/agent/course_history.py` | 提到过的每门课：修过、正在修、没修；课由代码找出，模型只选状态 |
| `services/agent/translate.py` | 中英互译；课号、数字有任何不同就弃用译文 |
| `services/llm/vllm_backend.py` 的 `chat()` | OpenAI 格式的 function calling |

开关：`LLM_TOOLS=true`（默认关）、`LLM_TOOLS_ALL`（所有问题都交给 LLM，用来做对照）、`LLM_THINKING`、`LLM_TOOLS_DRAFT`、`LLM_COURSE_HISTORY`（默认开；关掉就用词语规则判断修过哪些课）。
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
| 学生看到的答案是一段 `<tool_call>` 原文（盲评时发现，756 轮里 1 轮） | 查满 4 轮后用 `tool_choice: "none"` 禁止再查，这时 vLLM 不解析工具调用，模型仍想查，就成了普通文本 | 当作检查不通过：重写一次，还是这样就用规则引擎的答案 |
| “先修 CS 128 和 MATH 221 就能上 CS 225”，漏了离散数学 | 草稿写“还需要离散数学。你可以先修 MATH 221”，读起来像 MATH 221 就是离散数学。规则引擎的用户看到的也是这句 | 写明 “MATH 221 is for CS 173, not for CS 225 itself”。对学生有用，但模型照样说错，所以再查一次：说某门课满足“离散数学”或“线性代数”时，它必须在某个先修名单里 |
| “3.46，略低于 B+（3.3）” | 材料只有数字，等级是模型自己换算的 | 材料写明 “between B+ and A-”；另外检查两个数字、两门课的平均分谁高谁低 |
| “成绩高于 95% 的课”，其实是低于 | “95% of courses grade higher” 容易读反 | 改成 “lower than in 95% of ECE/CS courses” |
| “CS 173 是 CS 225 的先修，要先修完 CS 173”，这句对的话被检查退回，学生只看到规则引擎的答案 | 检查把 “prerequisite for” 后面整句里的课都当成被声称的对象 | 只看紧跟着的那一串课号。约 1,400 条旧答案里，旧写法标出 7 句，其中 6 句是对的；新写法只标出真错的那 1 句 |
| 六位盲评都指出：“500 级 ECE 没有 GPA 低于 3.5 的课”，其实有 5 门 | 按 GPA 排序时，成绩人数少于 100 的课被工具直接去掉，没告诉模型 | 排在后面并写明人数，不去掉 |
| “210 是不是很难”得到“没有这门课” | 模型用课号去搜索，而工具只返回依赖这门课的课 | 先给这门课自己的资料，再给依赖它的课 |
| 想学编程的商科学生得到“没有符合的课” | 几个过滤条件同时过严时只会逐个放宽；“coding” 又搜不到 CS 124 | 列出每个条件各挡住了什么，不行再一起放宽；“coding” 从入门课开始 |
| 问信道编码，没提 Coding Theory（ECE 556） | 模型加了“现在能上的”条件，它被挡住而没有任何说明 | 结果少于 5 门时，列出主题相符但缺先修的课 |
| “那几门有历年 GPA 吗？”答成了无关的 ECE 490 | 请求前预先查资料时，只看本次问题、草稿和上一句问话，**没看上一条回答**；草稿猜错对象，模型眼前就全是别的课 | 问题里有 “those”“the other one”“第二门” 而没写课号时，先查上一条回答里的课，并写明指的是它们；中间隔着闲聊也往前找 |
| “CS 423 在你能力范围内，你有先修”，其实不能上 | 两层：规则引擎把 “took 340 over 341” 听成两门都修过；检查又只看写着课号的那一句 | 前者见 [advisor_engine.md](advisor_engine.md) 最后一节；后者改为记住上一句说的是哪门课，并检查“没有先修要求”这种说法 |
| 比较 CS 415 和 CS 418，追问“这两门现在能上吗”，答案换成了 CS 416 | 模型又搜了一次，拿搜索结果替换了学生问的课 | 问题明确指“这两门”时，多出来的课会触发一次重写；重写后仍有就放行，因为事实没错，总比没有答案好 |
| 没人说不要，搜索却带着 `avoid="signal processing"`，相关课程被悄悄滤掉 | 从压测用的 trace 里看到：53 次搜索有 12 次照抄了 schema 里的示例，几乎都发生在带草稿的请求上 | 见下 |

**上面三条事实性错误改完之后，整体分数没有变。** 同一批 189 轮用 vLLM 上的真实模型重答，与旧答案盲评（两位 LLM 评委，左右位置互换，标准事先定好）：分差 +0.00 分（5 分制，95% 区间 −0.18 到 +0.19），两边都约 3.12 分。检查之后，这几类错误在新答案里不再出现，但只涉及几道题，不够改变平均分。结论只能是“没有改坏”。这些题在开发中已经看过，不能说明新题上的表现；先修检查的误报是评完之后才修的，不在这次比较里。数据：`artifacts/advisor_eval/20261226-clearer-facts/`。

上面四条是同一个问题：**工具悄悄藏了东西，然后说“没有”，模型只能照说。** 所以现在的规则是，搜索去掉任何东西都要说出来。把录下的 706 次搜索重放一遍，回答“没有匹配的课”的从 15 次变成 0 次；代价是结果平均从约 530 字符变成约 790 字符。

**改完之后再盲评：+0.42 分（95% 区间 +0.23 到 +0.62）**，同样的 189 轮、同样的规则，78 轮变好，36 轮变差。低年级 +0.70，研究生 +0.33，高年级 +0.23（区间含 0，不能算变好）。要注意的是，这些错误就是在这批题上找到的，所以它证明的是“找到的错误修好了”，不是“新问题也答得更好”；后者要用没看过的题测。数据：`artifacts/advisor_eval/20261227-tools-say-what-they-hide/`。

**后来用 180 轮没人看过的题测了：总体持平，+0.02 分（95% 区间 −0.19 到 +0.23）；低年级反而变差，−0.39（−0.73 到 −0.08）。** 高年级 +0.30、研究生 +0.14，区间都含 0。也就是说，+0.42 完全没有带到新题上：修好的是那批题里的错，不是回答问题的能力。以后只引用新题上的数字。数据：`artifacts/advisor_eval/20261227-unseen/`。

盲评也抓到一处新的退步：学生要“均分 3.5 以上”，回答的标题写着“超过 3.5”，下面却列了 3.43 和 3.40 的课。工具给的数字是对的，是模型自己放错了。现在代码会核对：标题写了 GPA 界限，列出的课就必须满足。在 1,134 条历史回答上它只触发 3 次，三次都对。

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
