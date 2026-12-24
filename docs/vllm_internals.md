# vLLM 内部机制：一个请求在 0.19.1 里走过的路

学习笔记。路径和函数名来自 vLLM v0.19.1 源码（`vllm/v1/`），结论后面标了本项目里对应的测量。版本之间会变，引用前先核对。

## 0. 一句话

> vLLM 是一个循环：每一步决定给哪些请求算多少个 token（scheduler），确认它们有 KV 块可用（KV cache manager），跑一次模型，再把新 token 发出去。

```text
HTTP process                          EngineCore process
------------                          ------------------
OpenAI API server                     run_busy_loop()            engine/core.py
  chat template, tokenize   --ZMQ-->    _process_input_queue()
  detokenize, SSE           <--ZMQ--    step():
                                          scheduler.schedule()          core/sched/scheduler.py
                                          executor.execute_model()      worker/gpu_model_runner.py
                                          sample (+ grammar mask)
                                          scheduler.update_from_output()
```

API 和引擎分属两个进程，分词和 JSON 处理不会挡住 GPU 循环。

## 1. Scheduler：没有 “prefill 阶段” 和 “decode 阶段”

`Scheduler.schedule()` 开头的注释是理解整个引擎的钥匙：每个请求只有两个数，**已经算过的 token** 和 **应该算到的 token**，调度就是让前者追上后者。

- 新请求差几千个，这就是 prefill。
- 正在生成的请求差 1 个，这就是 decode。
- 投机解码的请求差 1 + k 个。
- 命中 prefix cache 等于“已经算过”的起点更高。

所以 chunked prefill、prefix caching、speculative decoding 用同一段代码处理。

每一步的顺序：

1. `token_budget = max_num_scheduled_tokens`（默认配置下是 `max_num_batched_tokens`）。
2. **先排 running。** 每个请求拿到 `min(还差的, 剩余预算)`。decode 只要 1 个，所以已经开始的回答优先。
3. KV 块不够就**抢占**：FCFS 从 `running` 的末尾取，也就是最晚进来的；priority 策略取 `(priority, arrival_time)` 最大的。
4. **这一步没有发生抢占，才排 waiting。** 否则刚让出来的块又会被新请求占走。
5. 队首请求拿不到块就 `break`，后面的不会插队（head-of-line blocking）。例外：在等 grammar 编译、远端 KV 或 LoRA 名额的请求会被移到 `skipped_waiting`，后面的可以先走。
6. FCFS 策略**总是先看 `skipped_waiting`，再看 `waiting`**，而需要语法约束的请求一开始就进前者。所以“先来先服务”只在同一个队列里成立：排队时，新来的 `tool_choice: required` 请求会排到更早的普通请求前面。

**面试说法**："The scheduler has no prefill or decode phase. Each request has a number of computed tokens and a target, and every step spends a token budget to close the gap, running requests first."

## 2. KV 块：分配、复用、淘汰

- KV cache 在启动时一次分好，切成 16 个 token 一块。日志里的 `GPU KV cache size: 30,304 tokens` 就是总量。
- 只有**写满的块**能进 prefix cache。hash = `hash(父块 hash, 这一块的 token ids, extra keys)`（`kv_cache_utils.hash_block_tokens`）。带上父块，所以相同内容在不同位置不会误命中。
- 查找从头开始，第一个没命中就停。全部命中时也要重算最后一块，因为需要最后一个 token 的 logits（`get_computed_blocks` 的注释）。
- 请求结束后 `ref_cnt` 归零的块放进 free 队列，**内容还在**，直到被别人拿去用。所以 “KV 使用率 0%” 时 cache 仍然可能命中。
- 释放时按**从尾到头**的顺序入队，于是对话末尾先被淘汰，共享的系统提示活得最久。

**读命中率的陷阱**：`get_computed_blocks()` 每次被调用都会记一次统计，而排在队首、拿不到块的请求**每一步都会再查一次**。所以一旦有排队，`prefix_cache_hits / prefix_cache_queries` 就被这几个请求反复加权，不再是 “多少 prompt 不用算”。`prompt_tokens_cached / prompt_tokens` 每个请求只记一次，应该看它。

**本项目里看到的**：0.3 sessions/s 时前一个比值是 57–60%；同样到达序列的仿真按 “每个请求一次” 计算是 68–70%。我一开始把前者当成 cache 被淘汰的证据，结论下得过头。

## 3. 抢占：便宜地丢，昂贵地算

`_preempt_request` 释放所有块，把 `num_computed_tokens` 清零，再放回 waiting 的**最前面**。已经生成的 token 保留，但 KV 要重算（recompute）。
它的块刚被放进 free 队列，如果很快又轮到它，prefix cache 可能还能救回一部分。

**本项目里看到的**：Qwen3-8B、64 个并发时有 82 次抢占，首 token 中位数 3.8 s。把 KV 量化成 FP8 后，同样显存放下 2.3 倍的 token，抢占归零，吞吐 +32%。

## 4. Async scheduling：不等采样结果就排下一步

调度是 CPU 工作，GPU 在等它。`step_with_batch_queue()` 让下一步在上一步的 token 还没出来时就排好，用占位符（`num_output_placeholders`）代替未知的 token。

代价是和“需要先看到 token 才能决定”的功能冲突：CPU 版 n-gram 投机会让 vLLM 自动关掉它（日志有一行 warning，容易漏看），EAGLE 和 `ngram_gpu` 不会（`config/vllm.py`）。所以比较 “n-gram 开/关” 时，其实同时改了两件事。

## 5. Speculative decoding：什么时候值得

草稿一次猜 k 个 token，大模型一步验证 k + 1 个位置，接受最长的正确前缀，再加自己算的一个。

- 有用的前提：decode 受**显存带宽**限制，多算几个位置几乎不花时间。batch 小的时候成立。
- 没用的时候：batch 大，算力已经用上了，被拒绝的草稿就是浪费。
- 贪心解码时，理论上输出不变，因为每个 token 都由大模型验证。实际中批次形状不同，浮点误差可能翻转个别 token。
- n-gram 不需要模型，直接从 prompt 里抄；EAGLE-3 用大模型的中间层特征训练一个小头，接受率更高，但要占显存，也就是占 KV。

**投机遇到语法约束时，三个功能会互相踩。** 我在 agent 负载上开 `ngram_gpu`，3–13% 的 turn 失败，日志是 `Failed to advance FSM`。读代码后的解释：

1. Async scheduling 排下一步时还不知道草稿，先放 `-1` 占位。
2. 采样前，scheduler 用语法检查草稿，把不合法的改成 `-1`；`grammar_bitmask()` 从第一个 `-1` 往后不再加限制。
3. 但 GPU 上的执行器用的是**自己保存的原始草稿**，没有收到第 2 步的修改。不合法的 token 落在没有限制的位置上，大模型觉得通顺就接受了。
4. 结果返回后语法状态机拒绝它，请求失败。

单个请求时流水线不重叠，所以冒烟测试看不出来。CPU 版 `ngram` 会关掉 async scheduling，草稿在排进去之前已经检查过，所以 0 错误。这是已知问题（[#49694](https://github.com/vllm-project/vllm/issues/49694)，我是测到之后才查到的），维护者说 0.34.0 已修复。

测量见 [agent_serving.md](agent_serving.md) 和 [inference_optimization_report.md](inference_optimization_report.md) §7。

## 6. CUDA graph 和补齐

decode 的每一步形状几乎相同，所以 vLLM 启动时为一组 batch size 录好 CUDA graph，运行时**向上取整**到最近的一个，省掉 Python 和发射 kernel 的开销。大的 prefill 不走 graph。

**本项目里看到的**：block-FP8 的 GEMM 要求行数是 4 的倍数，而默认录了 batch 1 和 2，每一层都要补齐再裁剪，batch 1 的每个 token 多花约 0.55 ms。只录 `[4, 8, 16, ...]` 就省掉了，见 [fused_ops.md](fused_ops.md)。

## 7. 权重加载：顺序就是正确性

量化方法可以在加载时介入：`create_weights` 决定参数的形状和 loader，`process_weights_after_loading` 做收尾。在线 FP8 把权重放在 meta device 上，等最后一片到齐才真正分配。0.19.1 的实现在分配时把已经加载好的 bias 也换成了未初始化的内存。

这个 bug 告诉我三件事：吞吐测试看不到它；它只影响有 bias 的模型；排除法（换 kernel、关 CUDA graph）只能缩小范围，最后还是要读加载顺序。完整过程见 [inference_optimization_report.md](inference_optimization_report.md) §3.2。

## 8. 读指标

| 现象 | 先看 | 可能的原因 |
|---|---|---|
| 首 token 慢，`num_requests_waiting` > 0 | KV 使用率 | 接近 100%：KV 不够。不高：步预算或 `max_num_seqs` |
| 首 token 慢，没有排队 | `request_prefill_time_seconds`、`prompt_tokens_cached` 占比 | prompt 长，或 cache 被淘汰 |
| 每个 token 变慢 | `num_requests_running` | batch 变大，或长 prefill 插进来 |
| `num_preemptions_total` 在涨 | KV 使用率 | 工作在被丢掉重算：减少并发或压缩 KV |

## Interview Notes

### 60-second explanation

> "vLLM runs one loop. Each step, the scheduler has a token budget. It serves running requests first, then admits waiting ones if it can allocate KV blocks. It doesn't distinguish prefill from decode: a request just has computed tokens and a target. Memory is paged into blocks of sixteen tokens, full blocks are hashed with their parent, and freed blocks stay reusable until someone needs the space. If memory runs out, the newest request is preempted and recomputed later. On my agent workload that explains what I measured: at low load almost all the time is decode, and past the knee larger batches make every token slower, calls hold their blocks longer, the pool fills up, and queueing appears within a few percent of extra load."

### Deep-dive questions

1. *(L1) continuous batching 和 static batching 有什么区别？*
   Answer: 批次每一步重新组成。先结束的请求马上离开，新请求马上加入，不用等整批做完。
2. *(L2) 为什么 running 优先于 waiting？*
   Answer: 正在生成的用户能感觉到停顿，而且它们占着 KV，早点做完才能释放。代价是新请求的首 token 变慢。
3. *(L2) 全部命中 prefix cache 时，prefill 为什么不是 0？*
   Answer: 需要最后一个 token 的 logits 才能采样，而分配按块对齐，所以至少重算一块。
4. *(L3) 抢占为什么选 recompute 而不是 swap？*
   Answer: 重算可以分块并入正常批次，代码简单，而且 prefix cache 可能救回一部分；swap 要占 PCIe 带宽和主机内存。prompt 很长时结论可能反过来，这就是 KV offload 要解决的问题。
5. *(L3) priority 调度能保证高优先级请求的延迟吗？*
   Answer: 不能。它决定进入顺序和抢占对象，但同一批里大家共享每一步的时间。瓶颈在 decode 时，它几乎没有作用；我在 agent 负载上测到的正是这样。
6. *(L3) 投机解码、async scheduling 和 structured output 一起开会出什么问题？*
   Answer: 三者需要对“现在草稿是什么”有同一个答案。0.19.1 的 `ngram_gpu` 里，scheduler 过滤后的草稿没有传给 GPU 端，掩码和实际验证的 token 对不上，不合法的 token 被接受，随后请求失败。我在自己的负载上复现了它，选了没有这个问题的 CPU 版 n-gram，延迟收益相同。教训：错误率要和延迟放在同一张表里，否则 `ngram_gpu` 看起来和 `ngram` 一样好。
7. *(L3) 如果让你改 scheduler，会先改什么？*
   Answer: KV 不够时的队首阻塞。队首是一个没有命中的长 prompt 时，后面命中率高、只要几个块的请求也得等。可以让有限的几个请求越过它，同时用等待时间上限防止饿死。我用 `--scheduler-cls` 做了这个实验，见 [scheduler_overtaking.md](scheduler_overtaking.md)：模拟预测它几乎没有帮助，真机也一样：不过载时没有差别，过载时达标率多 5 ± 4 点、尾延迟更长，所以没有部署。做这个实验时还发现另一个顺序问题：需要语法的请求总是先走，对 agent 来说就是新 turn 插到做了一半的 turn 前面。

8. *(L3) n-gram 投机没有草稿模型，为什么 KV cache 还是变小了？*
   Answer: KV 的大小 = 显存预算 − 权重 − 预跑时的峰值。预跑会用 `max_num_seqs` 个请求走一遍采样器，每个请求一行词表大小的 logits（Qwen3 是 151,936 列）；开投机后还要用更多行再跑一遍 rejection sampler（`_dummy_sampler_run`）。在我的卡上少了 0.58 GiB，也就是 3.8k tokens。默认 `max_num_seqs` 是 256，而这块卡同时最多跑约 20 个请求，所以把它调小能换回 KV。后来测了：设成 32，KV 从 26,512 涨到 32,368 tokens，比不开投机的默认值（30,304）还多；负载高时达标率多 9–12 点（[agent_serving.md](agent_serving.md) §5）。

9. *(L3) 升级 vLLM 会改变模型的回答吗？*
   Answer: 会，而且不只是浮点误差。0.35.0 把 `tool_choice: required` 的约束从 JSON 数组换成模型原生的 `<tool_call>` 格式，26% 的调用选了别的工具；一个环境变量就能换回去。见 [vllm_upgrade.md](vllm_upgrade.md)。

### Student TODO

在 `Scheduler.schedule()` 里找到 “发生抢占的这一步不接纳新请求” 的那个 `if`，解释如果删掉它，KV 刚好满的时候会出现什么循环。
