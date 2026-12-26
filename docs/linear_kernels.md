# 换矩阵乘法 kernel：Machete、Humming 和 FP8 激活

Status: **Measured, not deployed**（2026-12-25/26，一块 H200 的 16 GB slice）。部署仍是 vLLM 0.19.1 + Machete。

## English summary

Qwen3-14B-AWQ stores its weights in 4 bits, but vLLM multiplies them in 16 bits. An H200 multiplies 8-bit numbers twice as fast. vLLM 0.35.0 can round the inputs of the 160 quantized layers to FP8 through its new Humming kernels, without a new checkpoint or calibration. I measured what that is worth for the recorded agent traffic, and whether the answers suffer.

@@SUMMARY@@
- **Quality:** FP8 changes answers but does not make them worse where I can measure it. 1,319 GSM8K questions, compared one by one: 95.3% right before, 95.5% after (+0.2 ± 0.7 points). 60 labelled tool calls: the same number right. It does choose another tool in 7–8% of about 130 recorded tool calls. INT8 decodes as fast but has the slower prefill (230 against 208 ms for 750 tokens), so I prefer FP8; its −0.7 ± 0.9 points on GSM8K are not a clear loss.
- **Which part helps:** the new kernels alone (16-bit) make decoding 29% faster for one stream and prefill 8% *slower*, and move the replay by +5 ± 4 points at 0.3 sessions/s (same version, same speculation). Rounding to FP8 is what makes prefill 14% faster and carries the load.
- **What it needs:** vLLM 0.35.0 with an open upstream fix ([PR 68304](https://github.com/vllm-project/vllm/pull/68304), not mine): without it the AWQ weights stay in memory twice and the model does not fit this slice.
- **Not deployed** until that fix is in a release. GSM8K says nothing about course advice, and all of this is one model on one GPU slice.

## 1. 为什么可能更快

AWQ 只压缩**权重**：INT4 存储，算的时候还原成 FP16，和 FP16 的**激活**（每层的输入）相乘。省的是显存和读显存的时间，矩阵乘法本身还是 16-bit。

- **decode** 每步每个请求只算几个 token，时间主要花在**读权重**上（memory-bound）。
- **prefill** 一次算几百到两千个 token，时间主要花在**乘法**上（compute-bound）。Hopper 的 tensor core 算 FP8 是 FP16 的两倍快，所以把激活也变成 8 bit，才能帮到它。

四种配置，权重都是同一份 INT4：

| 名字 | kernel | 激活 |
|---|---|---|
| `machete` | Machete，vLLM 在 H200 上的默认选择（0.19.1 和 0.35.0 都是） | FP16 |
| `humming_f16` | Humming，上游准备用来替换 Marlin 的新 kernel（[计划](https://github.com/vllm-project/vllm/issues/65560)） | FP16 |
| `humming_fp8` | 同上 | FP8，每个 token 当场算一个 scale，不需要校准 |
| `humming_int8` | 同上 | INT8，同样按 token |

vLLM 自己不会选 FP8 激活：对 AWQ 这种按组量化的权重，它的规则偏向 16-bit 激活（质量更稳），环境变量 `VLLM_HUMMING_INPUT_QUANT_CONFIG` 会跳过这条规则。`lm_head` 没有量化，不受影响。

`humming_f16` 这一行很重要：没有它，就分不清加速来自新 kernel 还是来自 FP8。日志确认了每次 160 个线性层都用了想要的 kernel（以前有一次“优化”根本没有执行，见 [fused_ops.md](fused_ops.md)）。

## 2. 单步速度

不开推测解码（草稿接受多少会盖住 kernel 的差别），KV 32,320 tokens，每种 2–3 次，次与次之间几乎都相差不到 1.5%（只有 INT8 的 16 路差 4%）：

| | prefill 256 | prefill 750 | prefill 2,000 | decode 1 路 | 8 路 | 16 路 |
|---|---:|---:|---:|---:|---:|---:|
| 0.19.1 `machete` | 90 ms | 241 | 636 | 32.0 ms/token | 32.9 | 33.9 |
| 0.35.0 `machete` | 90 | 243 | 638 | 33.5 | 34.5 | 35.3 |
| 0.35.0 `humming_f16` | 100 | 262 | 677 | 23.8 | 24.7 | 29.6 |
| 0.35.0 `humming_fp8` | **79** | **208** | **552** | 21.1 | 22.1 | 23.8 |
| 0.35.0 `humming_int8` | 81 | 230 | 577 | **20.0** | **21.2** | **23.3** |

- **Humming 和 Machete 读同样的 INT4 权重，单路 decode 却快 29%**，所以 Machete 在单路时并没有跑到显存带宽的极限。它的时间花在哪里，我没有查出来；要用 profiler 看 kernel 内部才能回答。
- decode 的加速大部分来自 Humming 本身（−29%），prefill 的加速全部来自 8-bit 激活（FP8 −14%，而 FP16 的 Humming 反而 +8%）。
- **FP8 没有让 prefill 快一倍。** 理论上的两倍只属于乘法；解包权重、量化激活、attention、归一化都不变。
- 0.35.0 用同一个 kernel 时，decode 也比 0.19.1 慢约 4%，prefill 一样。

## 3. 真实流量

录下的 agent 流量，开环回放，每档 300 秒、3 次重复，到达完全相同，配对相减。都开 n-gram 推测解码和 `--max-num-seqs 32`。基准是**现在的部署**，KV 32,368 tokens；其余 32,320。

| 配置 | 0.25/s：≤15 s | p50 | 0.3/s：≤15 s | p50 |
|---|---:|---:|---:|---:|
| 0.19.1 `machete`（部署的） | 77% | 11.0 s | 28% | 22.5 s |
| 0.35.0 `machete` | 57%（**−20 ± 8**） | 13.4 s | 16%（**−12 ± 7**） | 28.2 s |
| 0.35.0 `humming_f16` | 71%（−6 ± 7） | 12.1 s | 21%（**−7 ± 4**） | 26.7 s |
| 0.35.0 `humming_fp8` | **98%（+21 ± 10）** | **7.3 s** | **92%（+64 ± 11）** | **8.6 s** |

@@CAPACITY@@

和 0.35.0 自己的 `machete` 比（只换 kernel）：`humming_f16` 在 0.3/s 是 **+5 ± 4** 点，0.25/s 是 +14 ± 16；`humming_fp8` 是 **+76 ± 11** 和 **+41 ± 14**。慢的配置在同样时间里走到的 turn 更少（309 对 360）；只比两边都有的 turn，0.3/s 时 FP8 是 **+69 ± 11** 点，结论不变。0.19.1 是前一天测的；0.35.0 `machete` 那天也测过，是 59% 和 17%，和这次的 57%、16% 一致。

**单步只快了 14–37%，为什么达标率差这么多？** 我的解释，没有单独做实验证明：

1. 拐点附近有一个循环（[agent_serving.md](agent_serving.md) 第 3 节）：步子慢 → 请求占着 KV 更久 → KV 满、排队、抢占、cache 被淘汰 → 要重算的更多 → 更慢。0.3/s 时 Machete 每次调用排队 3.5 s，命中率掉到 64%；FP8 不排队，命中率 76%。FP8 不是把慢的变快了，而是让系统**没有掉进这个循环**。负载低时差距会小得多。
2. 开着推测解码时，0.35.0 每步给每个请求算 5 个 token，16 路就是 80 个。这时 decode 也开始受乘法限制，FP8 的好处比上面单路的数字更大。`humming_f16` 从 8 路到 16 路变慢 20%，FP8 只慢 8%，方向一致。

排除过的解释：回放固定了每次调用的输出长度，所以不可能是答得短；草稿接受率相同（14%）；KV 一样大。

## 4. 答案变差了吗

FP8 会舍入，所以**一定**改变一些答案。要问的是有没有变差。基准是 0.35.0 `machete`。前三行测了两遍（每遍重新启动引擎）：

| | `humming_f16` | `humming_fp8` | `humming_int8` |
|---|---:|---:|---:|
| 约 130 次录下的工具调用：选同一个工具 | 99% / 99% | 92% / 93% | 93% / 92% |
| 参数也相同 | 98% / 97% | 68% / 70% | 61% / 55% |
| 约 138 次文字回答：完全相同 | 89% / 92% | 27% / 28% | 11% / 11% |
| 60 道标注题，工具对（Machete 55） | 55 | 55 | 55 |
| 40 道搜索题，过滤条件全对（Machete 38） | 38 | 38 | 39 |
| 1,319 道 GSM8K（Machete 95.3%） | 95.4% | **95.5%** | 94.6% |
| 做错了原来对的 / 做对了原来错的 | 0 / 1 | 10 / 12 | 21 / 12 |
| 配对差，百分点 | +0.1 ± 0.1 | **+0.2 ± 0.7** | −0.7 ± 0.9 |

- 逐题配对，再用精确 McNemar 检验：只有**结果不同**的题才带信息。FP8 的区间排除了超过约 0.5 点的下降；60 道标注题只能发现大的损坏。
- 数学题的意义是“模型的能力有没有被破坏”，**不是**“选课建议有没有变差”。

## 5. 0.35.0 的显存问题

`--quantization humming` 直接加载 AWQ 会 OOM：打包的旧权重和转换后的新权重同时留在显存里。这是上游**已知**的问题（[issue 68195](https://github.com/vllm-project/vllm/issues/68195)），修复 [PR 68304](https://github.com/vllm-project/vllm/pull/68304) 还没合并。我用它的 7 行改动（[补丁](../infra/vllm-patches/humming_awq_memory.patch)，不是我写的），模型占 9.3–9.4 GiB，和 Machete 相当。转换还会在显存里留下空洞，所以要加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，否则 KV cache 偶尔差约 0.1 GiB 放不下。

## 6. 决定

**现在不部署。** 线上 0.19.1 没有这条路径；0.35.0 要打一个未合并的补丁。它进入正式版本后：

1. 用 [vllm_upgrade.md](vllm_upgrade.md) 第 5 节的清单升级，参数加 `--quantization humming`，环境变量加 `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8_e4m3"}'`。
2. 用 canary 先给 5% 的流量（[router.md](router.md) 第 7 节）。

这也修正了 vllm_upgrade.md 的结论“0.35.0 更慢，所以不升”：那只对默认的 kernel 成立。

## 7. 重现

需要 H200、装了 vLLM 0.35.0 和补丁的 venv，以及 `nvcc`（Humming 在启动时编译 kernel）。trace 和标注题的请求在 GPU 机器上，没有公开。

```bash
VENV=/path/to/venv35 MATH=gsm8k_test.jsonl bash scripts/linear_kernels.sh trace.json.gz cases.json.gz out
```

第 3 节的回放：`scripts/agent_matrix.sh`，参数是 `--session-rate 0.3 --duration 300 --ramp 90 --repeats 3`，每个配置写成 `名字|none|vLLM 参数`。

数据：[steps.jsonl](../artifacts/linear_kernels/steps.jsonl)，[replays.md](../artifacts/linear_kernels/replays.md)。
