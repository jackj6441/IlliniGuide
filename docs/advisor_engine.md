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
训练：`python -m scripts.train_intents --onnx-dir DIR --evaluate`，约 40 秒；推理约 2 ms，权重 3.6 MB。

训练数据 `backend/data/intents.v1.jsonl` 有 5,942 句，**是 6 个 LLM subagent 按标签说明写的合成语料，不是真实学生的提问**。
评估用 leave-one-author-out：测试某位作者时，模型从没见过这位作者的任何句子。随机切分会偏高，因为同一作者的句式会同时出现在两边。

| 没见过的作者 | 句数 | top-1 | top-3 |
|---|---:|---:|---:|
| 英文 a / b / c / d | 721 / 739 / 742 / 1127 | 87% / 90% / 86% / 85% | 98% / 97% / 97% / 97% |
| 中文 c | 259 | 91% | 98.5% |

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

