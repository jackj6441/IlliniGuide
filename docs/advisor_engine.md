# Conversation Engine（对话引擎）

Status: Implemented（公网站点正在使用，`backend/app/services/advisor/`）

## 1. 为什么需要它

公网站点没有 GPU，所以没有 LLM（`evidence_only`）。原来的流程是 `router → tools → 模板`，一次只看一句话。
真实用户测试里它有三类失败：

1. 追问丢上下文："the second one"、"anything else?"、"which is easier"。
2. 丢约束："400-level, GPA above 3.6, no heavy math" 只执行了其中一条。
3. 不会规划：先修链、多学期计划、"what does X unlock"。

引擎用确定性代码解决这三类问题。它不是 LLM，也没有假装是：页面仍标注 `evidence_only`。

## 2. 在系统里的位置

```text
POST /api/chat (message, history, completed_courses, context)
  └─ advising_service
       ├─ advisor.respond()          先试；能答就直接返回文字
       │    language → Turn          整理口语/中文/裸编号，解析 it / the second one
       │    intents.predict          44 个意图的概率（训练出来的分类器）
       │    engine.ANSWERS           每个意图一个函数；返回 None 就试下一个意图
       │    catalog / planning       整个课程表在内存里；先修 AND/OR 搜索
       └─ 原来的 router → tools → LLM   引擎答不了、出错，或真 LLM 更适合时使用
```

| 文件 | 职责 |
|---|---|
| `language.py` | 把一句话变成 `Turn`：课程、约束、指代 |
| `intents.py` + `intents.npz` | 判断学生在问什么（只用 numpy 推理） |
| `answers.py` / `advice.py` | 每个意图的回答：先给结论，再给证据 |
| `targets.py` / `needs.py` | "the ML one" 是哪门课；"needs linear algebra" 是哪条先修 |
| `catalog.py` | 课程表索引：先修条款、分学期成绩、反向先修 |
| `planning.py` / `plans.py` | 先修链搜索、逐学期排课、改计划 |
| `plan_edits.py` | 把“删 391、加 411、对换两学期”拆成操作，再重新检查先修 |
| `situations.py` | 同一意图里需要单独计算的问法：重修、推迟、计划总学分、“修完 X 能上什么” |
| `personal.py` | 学生说到自己时的回答：专业、基础、担心、还没修的课 |
| `lookups.py` | 多条件查数：逐学期成绩表、同一学期的两门课、“如果学分认可，能上什么” |
| `goals.py` | 职业目标（quant、游戏、芯片…）对应的主题和核心课，人工挑选 |
| `lists.py` / `single.py` / `compare.py` | 列表、单门课、比较 |
| `context.py` | 上一条回答留下的状态 |

一句话概括分工：**模型只决定“问的是什么”，答案全部由代码从课程数据算出来。** 所以分类错了会答非所问，但不会编造一门课或一个 GPA。

## 3. 关键设计

**状态放在客户端。** 每次回答带一个 `context`（显示了哪些课、用了什么筛选、计划是什么），浏览器下次原样送回。
Lambda 实例随时会被回收，所以服务端不能记会话；放数据库又要多一项服务。
代价是客户端可以伪造，因此 `context` 用 Pydantic 严格校验：课程编号格式、长度上限、`extra="forbid"`。
伪造的内容最多让用户看到自己选的课程，不会进入 SQL 或 prompt。

**先修链。** 先修是 AND/OR 表达式。搜索为每个 OR 选成本最低的分支（学期数、外系课、已停开的课都有成本），再做拓扑分层。
修过 CS 225 的学生一定修过 CS 128，所以会推断隐含先修，并在回答里写明这个假设。

**意图分类器。** 特征是哈希后的 word 1–3-gram 和 char 2–5-gram、上一条回答的类型（none / one / several / plan），
以及检索已经在用的 MiniLM 句向量；模型是 logistic regression。课程编号先换成 `crs`，因为“问的是什么”和具体课号无关。
中文单独一组权重：MiniLM 不懂中文，而且中文没有空格，所以每个汉字当成一个词。
训练：`python -m scripts.train_intents --onnx-dir DIR --evaluate`，约 1 分钟；推理约 2 ms，权重 3.7 MB。

训练数据 `backend/data/intents.v1.jsonl` 有 7,020 句，**是 7 个 LLM subagent 按标签说明写的合成语料，不是真实学生的提问**。
评估用 leave-one-author-out：测试某位作者时，模型从没见过这位作者的任何句子。随机切分会偏高，因为同一作者的句式会同时出现在两边。

| 没见过的作者 | 句数 | top-1 | top-3 |
|---|---:|---:|---:|
| 英文 a / b / c / d | 721 / 739 / 742 / 1127 | 89% / 90% / 88% / 86% | 98% / 98% / 97% / 97% |
| 英文 e / f（间接、口语的说法） | 1133 / 868 | 83% / 82% | 95% / 95% |
| 中文 c / f | 259 / 210 | 93% / 94% | 99% / 99.5% |
| 中文 z（写法差别最大） | 1220 | 68% | 83% |

top-3 有用，因为第一个意图答不了时（例如没有可比较的课）引擎会试下一个。

**有 LLM 时。** 后端接 vLLM 时，第一句事实类问题（介绍、比较、选课、先修）仍走 RAG + 工具 + LLM；
追问、计划和数据里没有的内容由引擎回答，因为它们依赖上一条回答的状态。

## 4. 取舍

| 选择 | 好处 | 代价 |
|---|---|---|
| 线性分类器，不是 LLM | 毫秒级、免费、可解释、不会编造课程 | 语气固定；一句话里问三件事时可能漏答 |
| 每个意图一个函数 | 好测试，互不抢答 | 新类型的问题要加标签、语料和函数 |
| 客户端状态 | 服务无状态，能随意扩容 | 请求更大，必须校验 |
| 课程表放内存 | 可以全表搜索 | 只适合几百门课；数据更新后要重新加载 |

**被否决的方案：浏览器里跑 LLM。** 用 WebLLM 试过 Qwen3.5-2B（q4）：首次下载约 1 GB，M2 上每个回答 14–69 秒，
而且会编造事实（例如说 ECE 391 是 CS 374 的先修课）。所以没有采用。

## 5. 失败模式

- 意图判断错：答非所问。`tests/test_conversations.py` 用整段对话防止退步；概率太低时会反问，不硬答。
- 主题词太宽：只提到一次的课会混进列表，所以有最低分数线。
- 引擎抛异常：记录日志，退回原来的工具流程，用户不会看到 500。
- 数据没有的内容（老师、作业量、考试、选课人数上限）：直接说没有。

## 6. 规则引擎为什么失败

第一版用约 25 个按顺序排列的正则 handler。针对测试者问过的问题，它的回答好了很多；换一批新问题，分数却没有变化。
这是 overfitting：规则记住的是见过的说法。教训有两条：

1. 只有**没见过的问题**才能证明进步。重放旧问题只能做 regression test。
2. “理解问题”适合用数据学，“计算答案”适合写代码。第一版把两件事都写成了规则。

## 7. 盲测结果

每轮由 3 个 LLM subagent 扮演学生（新生、高年级、研究生），在线上站点提**全新的问题**，逐条对照课程数据核实后打分。
标准是“ChatGPT 拿到同样的课程数据会怎么答”，5 分为持平或更好。

| 轮次 | 版本 | 问题数 | 新生 | 高年级 | 研究生/事实 | 平均 |
|---|---|---:|---:|---:|---:|---:|
| 2 | 正则规则引擎 | 约 135 | 2.14 | 2.15 | 2.51 | 2.27 |
| 3 | 意图分类器 | 130 | 2.53 | 2.33 | 3.16 | 2.68 |
| 4 | 分类器 + 重写的答案 | 123 | 3.13 | 2.52 | 3.15 | 2.92 |
| 5 | 加上按问法处理的 `situations` | 122 | 2.68 | 2.22 | 3.27 | 2.72 |
| 6 | 保留目标与约束、理解否定 | 123 | 2.95 | 3.05 | 2.98 | 2.99 |
| 7 | 记住条件后重新回答、多条件查数 | 126 | 2.98 | 2.78 | 3.39 | 3.06 |

2026-12-23 用另一套没见过的 63 轮问题测得 **2.44**（两位评委）。第 7 轮的题在修复后重测是 3.67，修复很可能主要让老题变好（两套题难度也可能不同）。见 [llm_agent.md](llm_agent.md) 第 5 节。

**结论：没有达到 ChatGPT 水平。** 第 4 轮以后平均分一直在 2.7–3.1 之间。每轮修好的问题都不再出现，但新问题会以新的方式出错。
剩下的失分主要是理解：丢掉前文的目标，把问题套进最近的模板，不能综合几个条件给出一个判断。
手写规则和函数已经接近上限，再往上需要 LLM 来理解问题和组织答案，而免费的 Lambda 跑不动合适的模型。
可行的下一步（Planned）：有 GPU 时让自托管的 vLLM 调用这些函数，事实仍由函数给出。

第 7 轮之后又修了一批错误（见 `test_conversations.py` 里的 “Round 7” 部分），**这批修复没有再做盲测**，只有回归测试。

局限：评分者是 LLM，不是真实学生；每轮问题不同，零点几分的差别不能当真；没有让 ChatGPT 回答同一批问题做对照。

**一条评测标签的更正。** `advising_cases.v1` 的 pre-11 原来认为修过 ECE 313 的学生还缺线性代数。
但 ECE 313 自己就要求 MATH 257 或 MATH 416，两门 CS 446 都接受，所以改成 `likely_ready`，并要求回答写明这个假设。
36/36 是改完标签后的结果；按旧标签是 35/36。

## 8. Interview Notes

### Resume bullet

"Built a deterministic multi-turn advising engine for a serverless RAG app: a 44-class intent classifier (n-gram + sentence-embedding logistic regression, about 2 ms, numpy only) routes questions to prerequisite-graph search and semester planning; evaluated with leave-one-author-out splits and blind user tests."

### 60-second explanation

"The public site has no GPU, so there is no LLM behind it. I split the problem in two. Understanding the question is fuzzy, so I use a small trained classifier. Computing the answer must be correct, so plain code does it from the catalog: prerequisites are AND/OR expressions, and the planner searches them. My first version used regex rules. It looked great on the questions I had seen and didn't improve at all on new ones, so I replaced the rules with the classifier and started measuring only on unseen questions."

### Deep-dive questions

Level 1

1. What is an intent classifier?
   Answer: It maps a sentence to one label, such as `difficulty` or `prerequisites`. The label picks the function that answers.
2. Why normalise "CS 225" to one token?
   Answer: The intent doesn't depend on the course number, so the model shouldn't spend weights on it.

Level 2

1. Why leave-one-author-out and not a random split?
   Answer: One author reuses phrasing. A random split puts near-duplicates on both sides and the accuracy is too high.
2. Why does the browser hold the conversation state?
   Answer: Lambda instances are recycled, and a database is one more thing to run. The cost is that the state is untrusted, so it is validated strictly.
3. What happens when the classifier is wrong?
   Answer: The student gets an answer to another question, but every fact in it is still from the data. The engine also tries the next intent when a function has nothing to say.

Level 3

1. How does the planner handle "A or B, and C"?
   Answer: For every OR it takes the cheapest branch by courses still needed, with extra cost for retired or outside courses, then it orders the set topologically and fills each semester under the credit and difficulty limits. It is greedy per semester, so it is not guaranteed to be optimal.
2. Why not just run an LLM on Lambda or in the browser?
   Answer: I tried a 2B model in the browser: about 1 GB to download, 14 to 69 seconds per answer, and it invented prerequisites.
3. What is the ceiling of this design?
   Answer: It can't reason about a situation nobody wrote a function for. An LLM can. With a GPU I would keep the engine as tools and let the self-hosted LLM write the answer.

### Tradeoffs and failure modes

见第 4 节和第 5 节。

### 你的 TODO

在 `backend/tests/test_conversations.py` 里加一段你自己真实会问的 3 轮对话。先写期望，再运行；如果失败，判断是意图错了还是答案函数错了。
