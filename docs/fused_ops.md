# 算子融合：SwiGLU + FP8 量化（vLLM 插件，CUDA）

状态：**Implemented（测量过，未用于公开网站）**，2026-12-22。vLLM 0.19.1，torch 2.10，H200 MIG 1g.18gb（16 SM），Qwen2.5-3B 离线 block-FP8。原始数据在 `artifacts/fused_ops/`。公开网站没有 GPU，不使用这里的内容。

## English summary

A profile of vLLM showed SwiGLU and the FP8 quantization after it running as two GPU kernels over the same data. I wrote one CUDA kernel for both and a vLLM graph pass that inserts it.

- **Kernel alone:** 2.2–2.4× faster than the two it replaces, with identical results on 4.39 million products.
- **Whole engine:** prefill time −4%, decode under −1%, because the fused part is a small share of GPU time.
- **Better value for less work:** a configuration change (CUDA graph sizes in steps of 4) made decode 6% faster at batch 1 and 2.
- **Limits:** one model (Qwen2.5-3B), one GPU slice, vLLM 0.19.1. The public site has no GPU and does not use it.

## 1. 结论

| 改动 | 范围 | 结果 | 输出是否改变 |
|---|---|---|---|
| CUDA graph 尺寸改为 4 的倍数（只改配置） | batch 1、2 的 decode | 每 token 9.96 → 9.40 ms（−5.5%）；9.93 → 9.29 ms（−6%）；batch ≥ 3 不变 | batch 1–3、8 相同 |
| 融合 kernel | 单个算子 | 快 2.2–2.4 倍 | 439 万个乘积全部相同 |
| 融合 kernel | 整个引擎 | prefill 时间 −3.8% 到 −4.2%；decode 不到 −1% | 50 个真实回答在串行时逐字相同 |

整体收益不大，这是预期内的：被融合的部分只占 GPU 时间的一小块（第 3 节）。

## 2. 这个模块做什么

中文解释：Qwen 的 MLP 是 SwiGLU：`down_proj(silu(gate(x)) * up(x))`。`down_proj` 是 FP8 矩阵乘，所以它的输入要先量化。原来分两个 kernel：

```text
原来:  GEMM → [Triton: silu × up] → 写 BF16 y 到显存 → [CUDA: 读 y，求每 128 个数的 scale，量化] → GEMM
融合:  GEMM → [CUDA: silu × up → scale → 量化，全程在寄存器里]                                  → GEMM
```

省下的是中间结果 y 的一次写、一次读，以及一次 kernel 启动。每行 y 有 11,008 个 BF16，即 22 KB。

三个部分（都在 `kernels/ig_fused_ops/`）：

1. `silu_mul_group_quant.cu`：每个 128 元素组用一个 warp（32 线程 × 4 元素），求最大值用 warp shuffle，不需要 shared memory。
2. PyTorch 算子 `ig.silu_mul_group_quant(x) -> (q, scale)`。scale 是 column-major，这是 CUTLASS GEMM 要求的布局。
3. `SiluMulGroupQuantFusionPass`：在 `torch.compile` 生成的 FX graph 上匹配并替换。vLLM 通过 entry point `vllm.general_plugins` 加载它，**不修改 vLLM 源码**。

vLLM 自带的同类 pass 只支持 AMD（`RocmAiterSiluMulFp8GroupQuantFusionPass`），NVIDIA 这条路径是空缺。

## 3. 先 profile，再决定优化什么

| GPU 时间占比 | batch 1 decode | batch 64，prefill 为主 |
|---|---:|---:|
| FP8 GEMM（CUTLASS） | 67% | 59% |
| lm_head（BF16） | 13% | — |
| 补齐到 4 行的复制和填充 | 约 6% | — |
| norm + 量化（vLLM 已融合） | — | 9.8% |
| 单独的量化（o_proj、down_proj） | — | 9.1% |
| attention | — | 7.6% |
| silu × up | — | 6.1% |

两个判断：

- 我原来以为融合能明显加快 decode。数据否定了这个假设：decode 时 MLP 的这部分不到 1%，瓶颈是 GEMM 读权重。融合主要帮 prefill，上限约 4–5%。
- 表里有一项没预料到：GEMM 要求行数是 4 的倍数，而 vLLM 默认为 batch 1、2 录制 CUDA graph，于是每一层都要补齐再裁剪。直接用 4 行的 graph 就省掉了，不用写代码：

```bash
vllm serve <block-FP8 model> --compilation-config '{"cudagraph_capture_sizes": [4, 8, 16, 32, 64]}'
```

## 4. 第一版 kernel 是错的，以及怎么发现的

**Bug**：第一版在随机输入上与原实现逐字节相同，速度也快，但质量检查显示 50 个回答里只有 16% 与原来相同。同一检查里“关 vs 关”是 100%，所以不是引擎的随机性。

**定位**：写了一个临时 pass，在引擎内对同一个真实输入同时跑两条路径。8,192 行的预热数据没有差异，真实 prompt 的某些层有 1–40 个字节不同，多次出现 `gate = -15`。

**Root cause**：Inductor 把 silu 编译成 Triton kernel，而 Triton 的 `exp` 是 `ex2.approx(x · log2 e)`，除法是 `div.full`，都是近似指令。我用的是更精确的 `expf` 和 `/`。439 万个可能的乘积中只有 **4** 个舍入到不同的 BF16，但真实激活值会反复命中它们；如果命中的是组内最大值，整组的 scale 都会变。

**Fix**：kernel 用内联 PTX 发出和 Triton 相同的两条指令。

**Verification**：`bench_kernel.py` 现在穷举所有 |gate| ≤ 128 的 BF16 值 × `up` 的全部 128 个尾数。它在旧 kernel 上报 4 个不同，在新 kernel 上报 0 个。

**What we learned**：

1. “随机输入逐 bit 相同”不能证明等价，罕见的舍入边界需要穷举或真实数据。
2. 新 kernel 并不比旧的更准确，只是与原来的行为一致。优化不应该悄悄改变模型输出。
3. 调试时还发现 pass 的缓存键没有包含 `fuse()` 的代码，改了代码仍会用旧的编译结果。现在键是整个源文件的哈希。

## 5. 引擎内 A/B

两边都用 `[4, 8, 16, 32, 64]` 的 graph 尺寸，关闭 prefix cache，交替运行两次（off、on、off、on）。表中是两次中位数的平均。

| 指标（ms） | off | on | 变化 |
|---|---:|---:|---:|
| prefill 1 × 800 tokens | 59.58 | 57.08 | −4.2% |
| prefill 1 × 3,200 | 237.72 | 228.66 | −3.8% |
| prefill 16 × 800 | 887.41 | 852.17 | −4.0% |
| prefill 64 × 800 | 3,517.66 | 3,376.72 | −4.0% |
| 每 token，batch 1 | 9.39 | 9.31 | −0.8% |
| 每 token，batch 16 | 9.98 | 9.92 | −0.6% |
| 每 token，batch 64 | 12.56 | 12.46 | −0.8%（在两轮的波动以内） |

质量检查（50 个真实 RAG prompt，temperature 0，参照为 off）：

| 并发 | 开 vs 关：完全一致 | 关 vs 关：完全一致 | 引用正确的课程（开 / 关） |
|---:|---:|---:|---:|
| 1 | 100% | 100% | 100% / 100% |
| 16 | 86% | 90% | 100% / 100% |

并发 1 是等价性的证据。并发 16 时 43 个对 45 个，50 个样本分不出差别。

并发 16 时每一步的 batch 组成取决于请求到达的时间，浮点结果随之变化，所以“关 vs 关”也不是 100%。判断标准是“开”是否落在这个噪声以内。

## 6. 局限

- 只测了一个模型、一种 GPU 切片。整卡 H200 的带宽与算力比例不同，收益会不同。
- 只匹配 128 元素分组、column-major scale 的 block-FP8；其他量化格式会原样跳过（`test_fuse.py` 有反例）。
- kernel 模仿的是 Triton 3.6 的近似指令。Triton 换实现后要重跑 `bench_kernel.py`。
- lm_head 占 decode 的 13%，还是 BF16，没有动：它与 embedding 共享权重，vLLM 不支持把它换成 FP8。

## 7. 运行

```bash
bash kernels/build.sh && pip install -e kernels
```

```bash
cd kernels && python bench_kernel.py
```

```bash
IG_FUSED_OPS=1 VLLM_DISABLE_COMPILE_CACHE=1 python kernels/bench_engine.py on --model /tmp/ig/fp8/q3b
```

pass 的测试不需要 GPU：`python -m pytest kernels/test_fuse.py`。

## 8. Interview notes

### Resume bullet

> Wrote a CUDA kernel and a vLLM compiler-pass plugin that fuse SwiGLU with FP8 block quantization on Hopper: 2.2–2.4× faster than the two kernels it replaces and 4% less prefill time end to end, with output equality checked over all 4.4M possible products.

### 60-second explanation

> "I profiled vLLM serving a block-FP8 model and saw that in every MLP the activation wrote a tensor to memory only for the next kernel to read it back and quantize it. I wrote one CUDA kernel that does both in registers, and a graph pass that swaps it in through vLLM's plugin interface. The kernel is over twice as fast, but it's a small slice of the total, so end to end it saves about four percent of prefill. The interesting part was correctness. My first version matched bit for bit on random data, yet greedy answers changed. Triton uses approximate exp and division instructions, and four products out of 4.4 million rounded differently. I matched the instructions and replaced the random test with an exhaustive one."

### Questions

1. *(L1) What is operator fusion?* Running several operations in one kernel so that intermediate results stay in registers instead of going through GPU memory.
2. *(L1) Why does FP8 quantization need a scale?* FP8 E4M3 only reaches 448 and has 3 mantissa bits. Dividing each group of 128 by max/448 makes its values use the full range.
3. *(L2) Why is a 2× faster kernel only about 4% end to end?* Amdahl's law. The two kernels are a small share of GPU time, and the GEMMs dominate.
4. *(L2) Why does it barely help decode?* A decode step processes one row per request, so the time goes into reading weights for the GEMMs, not into activations.
5. *(L3) Your kernel used a more accurate exp. Why was that a bug?* The goal was to replace an operator without changing the model's behaviour. A different result, even a more accurate one, invalidates earlier quality measurements.
6. *(L3) How would you get this into vLLM?* Generalize the existing AMD pass to the NVIDIA operator, put the kernel in the stable-ABI library, and test equality against the unfused graph. The plugin shows that the pattern matches and what it gains.

**Student TODO**：在 `test_fuse.py` 里加一个反例：gate 和 up 来自两个不同的张量时不应该融合。先预测 `_match_swiglu` 的哪一行会拒绝它，再运行。
