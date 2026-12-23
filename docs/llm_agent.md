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
