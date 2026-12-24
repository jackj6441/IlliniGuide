# Inference Optimization Report — vLLM on a 16 GB H200 MIG slice

**Status: Implemented (measured).** The measured numbers come from runs made with the commands in §10. The repository holds their summary tables (`artifacts/inference_bench/`); most raw request files stay on the GPU machine and are not published. Other numbers are labeled *analytic* (derived from a formula) or *hypothesis*.

**Date:** 2026-12-12 · **vLLM** 0.19.1 · **torch** 2.10.0+cu128 · **attention backend** FLASH_ATTN (vLLM's choice)

**Most important finding first.** The first FP8 configuration I benchmarked (`--quantization fp8`, vLLM's *online* FP8) was the fastest one, and it was **producing garbage text**. The speed harness could not see this because it measures tokens, not content. A separate quality gate (§3) caught it. I traced it to vLLM 0.19.1 overwriting every layer's biases while it loads (§3.2), worked around it with an offline block-FP8 converter (`backend/scripts/fp8_block_quantize.py`), and re-measured. **All FP8 claims below come from the offline block-FP8 runs that passed the quality gate.** The rejected online-FP8 runs are kept only as evidence of the incident.

## 0. Results at a glance

| Optimization (same workload) | Concurrency | Before → after | Effect | Why |
|---|---:|---|---|---|
| FP8 weights (offline block W8A8), Qwen2.5-3B | 1 | TPOT 13.7 → 10.3 ms | **1.33× output tok/s** (72 → 96) | decode streams ~45% fewer weight bytes per step |
| FP8 weights (offline block W8A8), Qwen2.5-3B | 64 | 1,914 → 2,214 tok/s | **1.16× throughput**, goodput 6.13 → 7.10 req/s | smaller weights; freed memory → +32% KV tokens; gain shrinks as batch grows |
| Quality gate on FP8 | — | similarity to BF16: online 0.025 → offline block 0.76 | **online FP8 rejected** (0% of answers name the course; 100% for block FP8) | vLLM 0.19.1 overwrites the loaded biases, proven in §3.2 |
| FP8 KV cache on top of FP8 weights, 3B | 64 | 2,214 → 2,209 tok/s; KV tokens 304,608 → 609,216 | **2× KV capacity**, no speed gain; similarity 0.76 → 0.52 (scale 1.0) → **0.61 (calibrated)** | capacity was not the bottleneck here; calibration recovers part of the quality |
| Prefix caching (2.6k-token shared system prompt) | 1 | TTFT 182 → 28 ms | **6.5× faster first token** | shared prefix's KV blocks reused instead of recomputed |
| Prefix caching | 64 | 347 → 1,825 tok/s; TPOT 167 → 28 ms | **5.3× throughput**; KV use 58% → 6% | without it, every request re-prefills 2.6k tokens on 16 SMs and chunked prefill steals decode steps |
| Quantization makes 7B fit at all | — | BF16 weights 14.2 GiB vs 14.4 GiB budget | BF16 7B: no room for KV; block FP8: 103,760 KV tokens; AWQ: 148,128 | memory, not compute, gates model size on this slice |
| AWQ-int4 vs block FP8, Qwen2.5-7B | 1 / 64 | TPOT 16.6 vs 18.7 ms / 1,033 vs 1,292 tok/s | **AWQ wins 11% at batch 1; FP8 wins 25% at batch 64**, goodput 0.16 vs 3.23 req/s | weight-only INT4 dequant cost grows with batch; FP8 GEMMs stay on tensor cores |
| Qwen3-8B-FP8 (8 KV heads) | 64 | KV 100%, **82 preemptions**, TTFT p50 3.8 s | first configuration bound by KV capacity | 144 KiB/token leaves only 30,880 tokens ≈ 20 live requests |
| **FP8 KV on the KV-bound Qwen3-8B** (calibrated or not: 1,027 and 1,024 tok/s) | 64 | KV 30,880 → 70,944 tokens; preemptions 82 → **0**; 779 → 1,027 tok/s; TTFT p50 3.8 → 0.93 s | **+32% throughput, 4× faster TTFT**; TPOT p50 45 → 58 ms | all 64 requests now fit in the KV pool and decode together, so per-token latency rises |
| SLO-safe gateway limit, Qwen3-8B-FP8 + FP8 KV | 4–64 sweep | TTFT p99 > 1 s from 12 streams; TPOT p50 > 50 ms from 56 | **`CHAT_MAX_INFLIGHT=8`**: 1.25 req/s at 100% SLO attainment (peak goodput 2.39 at 40, only 71%) | prefill queueing sets the tail before decode bandwidth sets the median |
| `--max-num-seqs 16` on block-FP8 3B | 64 | TPOT 26.9 → 13.2 ms, TTFT p50 0.45 → 11.1 s, 2,214 → 1,131 tok/s | half the throughput; per-token speed bought with queueing delay | requests wait inside vLLM instead of in the batch |
| n-gram speculative decoding, real RAG prompts | 1 / 64 | 71 → 95 tok/s / 2,128 → 2,008 tok/s | **+34% at batch 1, −6% at 64** | 42–47% draft acceptance; helps only while decode is bandwidth-bound with idle compute |

Later work (2026-12-22) on the same block-FP8 model is in [fused_ops.md](fused_ops.md): CUDA graph sizes in multiples of 4 (−5.5% time per token at batch 1) and a fused SwiGLU + FP8 quantization kernel (−4% prefill time).

## 1. Hardware: what we actually have

ICRN's GPU option is not a whole H200. `nvidia-smi -L` reports:

```text
GPU 0: NVIDIA H200 NVL
  MIG 1g.18gb  Device 0
```

| Property | Full H200 NVL | This MIG 1g.18gb slice | How we know |
|---|---:|---:|---|
| SMs | 132 | 16 | `torch.cuda.get_device_properties(0).multi_processor_count` |
| Usable memory | 141 GB | 16.0 GiB | `torch.cuda.mem_get_info()` |
| HBM bandwidth | 4.8 TB/s | ~600 GB/s (1/8 of memory slices) | *analytic*; the roofline fit in §6 independently lands at ~645 GB/s |
| Native FP8 tensor cores | yes | yes (Hopper) | FP8 kernels run, see §3 |
| `nvidia-smi` utilization / memory | yes | **`[Insufficient Permissions]`** | MIG guest cannot read device counters |

Consequences that shaped every experiment:

1. **Memory is the first-class constraint.** Qwen2.5-7B in BF16 is 14.2 GiB of weights; at `--gpu-memory-utilization 0.90` (14.4 GiB) there is essentially no KV cache left. A 7B/8B model only serves on this slice when quantized. Qwen3-32B (≈61 GiB BF16, ≈19 GiB AWQ) does not fit at all; it is **not** part of this project's evidence.
2. **"GPU utilization %" cannot be measured here** (no NVML counters inside MIG). Instead we report model-bandwidth utilization (MBU) derived from measured TPOT (§6). That is a better metric for decode anyway: decode is bandwidth-bound, and SM "utilization" says little about it.

## 2. Methodology

The harness is `backend/scripts/vllm_bench.py`, run against vLLM's OpenAI-compatible server directly (not through FastAPI) so that the serving configuration is the only variable. `scripts/run_vllm_config.sh` starts one configuration, waits for `/v1/models`, runs the harness, records vLLM's own startup capacity lines, and stops the server before the next configuration.

**Workload (synthetic, controlled).** Each request = shared system prefix (≈300 words) + unique user body (600 words) → ≈1.2k prompt tokens; `max_tokens=256` with `ignore_eos=true`, so every configuration does identical prefill and decode work. A unique per-request tag prevents accidental prefix-cache hits beyond the shared system prompt. The shared prefix mirrors IlliniGuide, where every chat carries the same advising system prompt. Temperature 0.

**Load model.** Closed loop: exactly *C* requests in flight; a worker sends its next request when the previous one ends. Levels C ∈ {1, 4, 16, 64}; requests per level = max(16, 4C). Four warmup requests precede the first level.

**Metrics** (client-side, per request; aggregated per level):

| Metric | Definition | Dominated by |
|---|---|---|
| TTFT | send → first content token | queueing + prefill |
| TPOT | (E2E − TTFT) / (output tokens − 1) | decode step time |
| ITL | gap between consecutive streamed chunks | decode step time (+ scheduler hiccups) |
| Output tok/s | Σ completion tokens (exact, `stream_options.include_usage`) / level wall time | batch size × step rate |
| Goodput | requests/s meeting TTFT ≤ 1000 ms **and** TPOT ≤ 50 ms | the SLO-respecting part of throughput |

Server-side, the harness samples vLLM `/metrics` every 0.5 s: max KV-cache usage, max running/waiting requests, preemptions, prefix-cache hit rate, speculative-decoding acceptance.

**Quality gate** (`backend/scripts/quality_probe.py`, `scripts/quality_matrix.sh`). Speed runs use `ignore_eos` on synthetic text, so they are blind to output correctness. Every precision change is therefore also run on 50 production-format RAG prompts (`build_rag_workload.py`: the real `course_qa` system prompt plus real UIUC course descriptions), greedy decoding, thinking disabled. Each answer is compared with the same model's BF16 answer: exact-match rate, mean `difflib` similarity, and **course named** (does the answer contain the course ID that the question asked about?). That last check separates text from garbage and nothing more: an answer can name the course and still be wrong. It was called "citation rate" here until December 2026, which was misleading: answers that name their source are only 0–26%, for BF16 as well. The 7B BF16 reference does not fit the slice, so it runs with `--cpu-offload-gb 8 --enforce-eager`. That is slow, but the gate only needs its answers to be correct, not fast.

**Threats to validity.** One run per configuration (no repeated trials, so differences under ~5% are noise-level; one repeat of a 64-stream level agreed within 0.5%). Synthetic text, not real queries (except §3 quality and §7, which use the production RAG prompt format). Closed-loop load hides arrival burstiness. `generation_config.json` overrides (repetition_penalty 1.05) apply equally to all runs. MIG neighbors on the same physical H200 may share some resources. Similarity to BF16 is a proxy, not a correctness score: two correct answers can be worded differently. Rerunning the same configuration on the same machine reproduced all 50 greedy answers byte for byte (one rerun each for 3B BF16 and Qwen3-8B-FP8), so in this setup a drop below 1.0 points to the configuration change. Another batch composition, GPU or vLLM version can also change greedy output; that was not tested. The gate has only 50 prompts and one model answer as its reference. Greedy divergence also compounds: one flipped token early changes the rest of the answer, so similarity falls fast even for small numeric changes. That is why "course named" is the pass/fail signal and similarity is the ranking signal.

## 3. Precision: BF16 vs FP8 weights vs FP8 KV (Qwen2.5-3B-Instruct)

### 3.1 Speed (quality-gated configurations only)

| config | conc | out tok/s | TTFT p50 / p99 ms | TPOT p50 ms | goodput req/s | max KV % |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 72 | 57 / 80 | 13.7 | 0.28 | 0.5 |
| BF16 | 16 | 860 | 410 / 794 | 17.0 | 3.36 | 6.2 |
| BF16 | 64 | 1,914 | 474 / 3,102 | 31.2 | 6.13 | 24.4 |
| block FP8 W | 1 | 96 | 54 / 74 | 10.3 | 0.37 | 0.4 |
| block FP8 W | 4 | 383 | 173 / 216 | 9.8 | 1.49 | 1.2 |
| block FP8 W | 16 | 1,122 | 366 / 750 | 12.8 | 4.38 | 4.6 |
| block FP8 W | 64 | 2,214 | 451 / 2,936 | 26.9 | 7.10 | 18.4 |
| block FP8 W + FP8 KV | 64 | 2,209 | 461 / 2,958 | 26.9 | 7.05 | 9.2 |

(Full table with p99s, goodput and queue depth for every level: `artifacts/inference_bench/REPORT.md`. BF16 at concurrency 4: 268 tok/s, so block FP8 is 1.43× there.)

**Reading it.** The offline block-FP8 checkpoint stores each decoder projection weight as FP8 E4M3 with one scale per 128×128 tile. vLLM quantizes activations at run time (per token, per 128-channel group), and the GEMMs run on Hopper FP8 tensor cores. Embeddings, norms, biases and the tied LM head stay BF16, which is why weights drop from 5.79 to 3.23 GiB rather than halving. Two effects stack: (1) at small batch the step is weight-bandwidth bound, so fewer bytes → lower TPOT (1.33× at batch 1, 1.43× at batch 4); (2) the 2.6 GiB freed becomes KV cache (229,920 → 304,608 tokens). The gain shrinks to 1.16× at 64 streams: the step is no longer dominated by reading weights, and the per-group activation quantization adds work that grows with batch.

FP8 KV cache halves bytes per cached token and doubles capacity. It did not speed anything up here, because the run never needed more than ~18% of the pool, and it cost quality: with no scales in the checkpoint vLLM stores K and V with scale 1.0. §3.3 calibrates the scales and moves FP8 KV to the workload where capacity is the bottleneck.

### 3.2 Quality gate, and the online-FP8 incident

50 production RAG prompts, greedy, each compared with the same model's BF16 answers:

| configuration | reference | exact match | mean similarity | course named | verdict |
|---|---|---:|---:|---:|---|
| online FP8 (`--quantization fp8`), 3B | 3B BF16 | 0.00 | **0.025** | **0%** | **rejected: garbage text** |
| online FP8 + FP8 KV, 3B | 3B BF16 | 0.00 | 0.025 | 0% | rejected |
| online FP8, 7B | 7B BF16 (CPU offload) | 0.00 | 0.028 | 0% | rejected |
| **offline block FP8, 3B** | 3B BF16 | 0.16 | **0.76** | **100%** | pass |
| offline block FP8 + FP8 KV, 3B | 3B BF16 | 0.00 | 0.52 | 100% | pass, with visible drift |
| **offline block FP8, 7B** | 7B BF16 (CPU offload) | 0.26 | **0.82** | **100%** | pass |
| AWQ-int4, 7B | 7B BF16 (CPU offload) | 0.08 | 0.58 | 100% | pass |
| Qwen3-8B-FP8 (pre-quantized) | 7B BF16 (different model) | 0.00 | 0.44 | 100% | pass (course named only; similarity not comparable across models) |

What "garbage" looked like (same prompt, ECE 145): BF16 answered with the catalog description of the first-year design lab; online FP8 produced `UNSZA摅1ALEZAgary messageZAZAZA…`.

**Bisecting the cause** (`scripts/quick_answer_check.sh`, 4 greedy answers per configuration, Qwen2.5-3B):

| variant | vLLM code path | output |
|---|---|---|
| BF16 control | unquantized | correct |
| online FP8, CUTLASS FP8 GEMM (default) | `Fp8OnlineLinearMethod` + `CutlassFP8ScaledMMLinearKernel` | garbage |
| online FP8, CUTLASS disabled (`VLLM_DISABLED_KERNELS`) | `Fp8OnlineLinearMethod` + `ChannelWiseTorchFP8ScaledMMLinearKernel` | garbage |
| online FP8, `--enforce-eager` (no CUDA graphs / torch.compile) | `Fp8OnlineLinearMethod` | garbage |
| Qwen3-8B-FP8 checkpoint | `Fp8LinearMethod` + CUTLASS | correct |
| **our offline block-FP8 checkpoint** | `Fp8LinearMethod` + CUTLASS | **correct** |

So the GEMM kernel, CUDA graphs, compilation and the hardware's FP8 support are ruled out. What is left is the online loading path.

**Root cause: the biases are overwritten.** Found by reading the loader and proven with `backend/scripts/fp8_online_repro.py`:

1. `Fp8OnlineLinearMethod.create_weights` creates the weight on the *meta* device and wraps its loader, so the layer is quantized as soon as all weight shards have arrived.
2. Only after that does the linear layer register its **bias**, on the GPU, with the normal loader.
3. Checkpoint tensors arrive in alphabetical order: `q_proj.bias` before `q_proj.weight`, and `v_proj.weight` last. All biases are loaded by then.
4. The last weight triggers `materialize_layer`, which replaces **every** tensor of the layer with `torch.empty`, not only the meta ones. The biases are gone.

| check (Qwen2.5-3B, vLLM 0.19.1) | layers with a wrong q/k/v bias | output |
|---|---:|---|
| online FP8 | **36 of 36** (relative error up to 1.0) | garbage |
| online FP8, materialize only meta tensors | 0 of 36 | correct sentence |
| BF16 control | 0 of 36 | correct sentence |

The weights themselves were always fine: the quantizer's scale matches max\|w\|/448, and the relative error is 2.65% for every projection. It is the same 2.65% for the merged q/k/v and gate/up weights, so "one scale shared by merged weights", a guess in the open vLLM issue [#51456](https://github.com/vllm-project/vllm/issues/51456), is not the cause. Qwen3 has no such biases, which explains why the bug depends on the model.

The fix is one condition, `and tensor.is_meta`. After finding it I checked upstream: vLLM made the same change in [#41424](https://github.com/vllm-project/vllm/pull/41424), released in 0.21.0, for a different model. So this is not a new vLLM bug, and I claim no upstream fix. This project stays on the offline block-FP8 checkpoint because that is what the measurements below used. Raw output: `artifacts/inference_bench/fp8_online_root_cause/`.

**Why block scales.** One scale per 128×128 tile means an outlier only coarsens its own tile. A single per-tensor scale lets one large value shrink the resolution of the whole matrix (`test_outlier_only_hurts_its_own_block` in `tests/test_fp8_block_quantize.py`). Block-FP8 decode took 10.3 ms against 9.4 ms for the (broken) per-tensor run on the same bytes. More than half of that gap is not scale work: vLLM records CUDA graphs for batch 1 and 2, the block kernel needs 4 rows, and the padding costs about 0.55 ms ([fused_ops.md](fused_ops.md)).

**What this changes in the earlier numbers.** The online-FP8 speed runs (`q3b-fp8w`, `q3b-fp8w-fp8kv`, `q7b-fp8w`, `q3b-fp8w-maxseqs*`) did real work: with `ignore_eos` they read the same FP8 bytes and ran the same kernels. They remain valid *timing* measurements, and §6 still uses one as a bandwidth data point. But they are **not deliverable configurations**, so no claim in this report rests on them.

### 3.3 Calibrated FP8 KV cache, and where it pays off

**What calibration does.** `backend/scripts/kv_scale_calibrate.py` runs the BF16 model on 32 RAG prompts that are not in the quality set (indices 100+), records each layer's absolute maximum of Q, K and V, and writes `scale = 1.25 × amax / 448` into the FP8 checkpoint as `*_proj.output_scale`. vLLM's `Fp8Config` loads those names as `attn.{q,k,v}_scale`; after this, the startup warning `Using KV cache scaling factor 1.0` disappears. Q and K are rotated by RoPE after projection (after `q_norm`/`k_norm` in Qwen3), and a rotation can move magnitude between the two halves of a dimension pair, so the calibrator records the maximum *pair norm*. That bounds every rotated value at every position (`test_rope_bound_covers_every_rotation`). The 1.25 headroom covers inputs larger than any seen during calibration. Qwen3-8B BF16 (16 GiB) does not fit the slice, so its calibration pass ran on CPU.

Measured scales, Qwen2.5-3B: K 0.030–0.337 (K absmax up to ~120, a sign of Qwen2.5's large K outliers), V 0.006–0.086. Qwen3-8B: K 0.050–0.631, V 0.0009–0.218.

**Quality** (50 RAG prompts, greedy; reference = the same weights with BF16 KV):

| model | FP8 KV scales | mean similarity | exact match | course named |
|---|---|---:|---:|---:|
| same-config rerun (noise floor), 3B BF16 | — | **1.00** | 1.00 | 100% |
| Qwen2.5-3B block FP8 | 1.0 (none in checkpoint) | 0.54 | 0.02 | 100% |
| Qwen2.5-3B block FP8 | calibrated | **0.59** | 0.02 | 100% |
| same-config rerun (noise floor), Qwen3-8B-FP8 | — | **1.00** | 1.00 | 100% |
| Qwen3-8B-FP8 | 1.0 | 0.74 | 0.10 | 100% |
| Qwen3-8B-FP8 | calibrated | **0.75** | 0.12 | 100% |

The rerun rows show the gate has no run-to-run noise, so these drops are real, if small in meaning: every configuration still cites its source 100% of the time. (Against the 3B BF16 model, the full chain FP8 weights + FP8 KV goes 0.52 → 0.61 with calibration.) Calibration helps Qwen2.5-3B and barely matters for Qwen3-8B. That matches how FP8 works: E4M3 is a floating-point format, so its *relative* precision is the same at any magnitude, and a scale mainly decides whether values underflow into subnormals or overflow past 448. Qwen3 normalizes Q and K per head (`q_norm`/`k_norm`), so its values already sit in a comfortable range at scale 1.0. Qwen2.5's raw K, with outliers near 120, gains more. Calibration does not close the gap to BF16 KV. *Hypothesis:* the rest comes from the FP8 attention kernel, which also quantizes the softmax probabilities, and `prob_scale` stays 1.0 because vLLM has no checkpoint name for it in this format.

**Speed where KV capacity is the bottleneck.** Qwen3-8B-FP8 at 64 concurrent requests (identical workload to §5):

| KV cache | KV tokens | max KV % | preemptions | max running | out tok/s | TTFT p50 / p99 | TPOT p50 / p99 | goodput req/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 30,880 | 100 | 82 | 47 | 779 | 3,849 / 15,023 ms | 45.4 / 81.5 ms | 0.11 |
| FP8, calibrated | 70,944 | 79 | **0** | 64 | **1,027** | **927 / 5,943 ms** | 58.3 / 60.8 ms | 0.34 |

FP8 KV more than doubles the pool (2× from bytes, plus 0.6 GiB more KV memory after startup profiling). Preemption disappears, all 64 requests decode at once, throughput rises 32%, and TTFT p50 drops 4×. The cost shows up in TPOT: a 64-wide batch reads more KV per step than a 47-wide one, so TPOT p50 rises past the 50 ms SLO, and goodput stays low. Removing the KV bottleneck exposes the next ones, decode bandwidth and prefill queueing; §8.1 picks the concurrency limit that respects both.

## 4. Prefix caching (long shared system prompt)

Model: Qwen2.5-3B BF16. Workload: 2,000-word (~2.6k-token) shared prefix + 100-word unique question, 64 output tokens — the shape of a RAG/agent request with a long fixed instruction block.

| prefix caching | conc | out tok/s | TTFT p50 / p99 ms | TPOT p50 ms | goodput req/s | prefix hit | max KV % | max waiting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| on | 1 | 71 | 28 / 160 | 13.8 | 1.10 | 88.6% | 1.0 | 0 |
| off | 1 | 61 | 182 / 183 | 13.8 | 0.95 | – | 1.0 | 0 |
| on | 16 | 805 | 213 / 347 | 16.4 | 12.58 | 92.9% | 2.2 | 0 |
| off | 16 | 285 | 632 / 2,595 | 46.1 | 3.41 | – | 15.2 | 12 |
| on | 64 | 1,825 | 464 / 871 | 27.7 | 28.51 | 94.0% | 6.2 | 27 |
| off | 64 | 347 | 1,006 / 10,762 | 167.4 | **0.00** | – | 58.0 | 60 |

TPOT is identical at concurrency 1 (decode does not care), but under load the no-cache server is dominated by prefill: 64 requests × 2.6k tokens must each be computed on 16 SMs, and vLLM's chunked prefill (2,048-token step budget, visible as `compile range (1, 2048)` in the server log) mixes those chunks into decode steps, so every running request's TPOT inflates to 167 ms. KV use is 10× higher without caching because each request holds a private copy of the same prefix. Goodput at the 50 ms TPOT SLO falls to **zero** at 64 concurrent requests without prefix caching.

**IlliniGuide implication:** keep the system prompt byte-identical and *first* in the message list; any per-request text before it (timestamps, user names) destroys the hit rate.

## 5. 7B/8B-class models on 16 GB: quantization decides what fits

| config | weights GiB | KV GiB | KV tokens | TPOT c=1 | tok/s c=64 | TTFT p50 c=64 | max KV % / preemptions c=64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B BF16 | 14.19 (*analytic*) | ≈0 | — | does not fit | — | — | — |
| Qwen2.5-7B block FP8 (offline) | 8.14 | 5.54 | 103,760 | 18.7 ms | 1,292 | 785 ms | 54% / 0 |
| Qwen2.5-7B AWQ-int4 (Marlin) | 5.29 | 7.91 | 148,128 | 16.6 ms | 1,033 | 1,010 ms | 38% / 0 |
| Qwen3-8B FP8 (pre-quantized, block-wise) | 8.80 | 4.24 | 30,880 | 20.0 ms | 779 | 3,849 ms | **100% / 82** |

* **AWQ vs FP8.** AWQ stores 4-bit weights, so it reads fewer bytes per step and wins at batch 1 (16.6 vs 18.7 ms). But its Marlin kernel dequantizes to BF16 and runs BF16 math, and that work grows with batch. FP8 runs natively on Hopper tensor cores, so FP8 wins at 64 streams: +25% throughput, and TPOT 46 vs 58 ms. That is the difference between meeting the 50 ms TPOT SLO and missing it (goodput 3.23 vs 0.16 req/s). Measured AWQ TPOT is 49% above the bandwidth roofline (§6): so bandwidth does not explain it. The dequantizing kernel is my hypothesis; I have not profiled it. Both passed the quality gate; block FP8 tracked BF16 more closely (similarity 0.82 vs 0.58).
* **GQA matters as much as parameter count.** Qwen3-8B has 8 KV heads (vs 4 for Qwen2.5-7B) → 144 KiB/token vs 56 KiB/token. With only 4.24 GiB left after weights, it holds 30,880 tokens ≈ 20 live 1.5k-token requests. At 64 concurrent the pool hits 100%, the scheduler preempts (evicts and later recomputes) 82 times, and TTFT p50 jumps to 3.8 s. Calibrated FP8 KV cache fixes this (§3.3): 70,944 tokens, 0 preemptions, TTFT p50 0.93 s, +32% throughput.
* Qwen3 ships with "thinking" enabled by its chat template; the quality probe disables it (`chat_template_kwargs.enable_thinking=false`). Production use of Qwen3 in IlliniGuide would need the same flag in `VLLMRemoteClient`.

## 6. Does the mental model predict the measurements?

`backend/scripts/capacity_model.py` computes parameter count, weight bytes, KV bytes per token and KV capacity from a model's `config.json`.

**Weight memory** (analytic vs vLLM's "Model loading took X GiB"):

| model | predicted | measured |
|---|---:|---:|
| Qwen2.5-3B BF16 | 5.75 GiB | 5.79 GiB |
| Qwen2.5-3B FP8 | 3.16 GiB | 3.23 GiB (block; includes tile scales) |
| Qwen2.5-7B FP8 | 8.11 GiB | 8.14 GiB (block) |
| Qwen3-8B FP8 | 8.79 GiB | 8.80 GiB |

**Decode roofline.** A decode step must stream (decode-time weights + live KV) from HBM, plus some fixed per-step cost (kernel launches, sampling, scheduling). Model: `TPOT ≈ a + bytes_per_step / BW`. Two batch-1 measurements of the same architecture (3B BF16 at 13.7 ms; 3B per-tensor FP8 at 9.4 ms) determine `BW ≈ 645 GB/s` and `a ≈ 4.1 ms`. That is consistent with the slice owning 1/8 of a 4.8 TB/s H200 NVL (≈600 GB/s). The FP8 point is from the online-FP8 run: its numerics were wrong (§3.2), but it read the same bytes through the same kernel, so it is valid as a timing measurement. This is a two-point fit with no error bar of its own; its value is in predicting *other* configurations:

| configuration | decode bytes @B=1 | predicted TPOT | measured TPOT | error |
|---|---:|---:|---:|---:|
| Qwen2.5-3B block FP8 | 3.42 GB | 9.4 ms | 10.3 ms | +10% |
| Qwen2.5-7B block FP8 | 7.69 GB | 16.0 ms | 18.7 ms | +17% |
| Qwen3-8B FP8 (block) | 8.39 GB | 17.1 ms | 20.0 ms | +17% |
| Qwen2.5-7B AWQ-int4 | 4.53 GB | 11.1 ms | 16.6 ms | **+49%** |

Dense FP8/BF16 kernels land within ~10–17% of the bandwidth model, and the block-scaled ones sit in that band rather than on the line: part of the gap at batch 1 is padding to 4 rows (about 0.55 ms for the 3B model, see [fused_ops.md](fused_ops.md)), and the rest is unexplained. AWQ does not land near the model at all, which fits the hypothesis that the INT4 dequantizing kernel is compute-limited on 16 SMs. No kernel profile confirms that yet.

**Model-bandwidth utilization (MBU)** at batch 1, against a nominal 600 GB/s (= analytic floor TPOT / measured TPOT): 3B BF16 76%, Qwen3-8B FP8 70%, 3B block FP8 55%, 7B AWQ 46%, 7B block FP8 69%. MBU replaces "GPU utilization %", which this MIG slice cannot report. Smaller and faster steps score lower because the fixed ~4 ms per-step cost is a larger share of them.

## 7. Speculative decoding (n-gram prompt lookup) on the production RAG prompt

Workload: 200 prompts in exactly the format IlliniGuide's `course_qa` path sends (production system prompt + "Retrieved evidence:" lines), with real UIUC course descriptions from the public Course Explorer XML API (`backend/scripts/build_rag_workload.py`). Natural EOS, temperature 0; answers average ~70 tokens over ~430-token prompts. Model: Qwen2.5-3B BF16. Draft: `{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 5}`. There is no draft model: candidate tokens are copied from earlier occurrences in the prompt.

| conc | baseline tok/s | n-gram tok/s | change | baseline TPOT p50 | n-gram TPOT p50 | acceptance rate | goodput req/s (base → ngram) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71 | 95 | **+34%** | 13.7 ms | 10.5 ms | 42% | 1.02 → 1.34 |
| 4 | 257 | 221 | −14% | 14.4 ms | 16.8 ms | 45% | 3.55 → 3.07 |
| 16 | 750 | 672 | −10% | 17.2 ms | 21.2 ms | 46% | 10.08 → 9.04 |
| 64 | 2,128 | 2,008 | −6% | 22.0 ms | 24.2 ms | 47% | 25.69 → 24.76 |

Speculative decoding trades extra compute (verifying 4 draft tokens per step) for fewer sequential, memory-bound steps. At batch 1 the GPU has idle compute, so ~1.8 accepted tokens per verification step is nearly free: +34%. Once 4+ sequences share each step, the step is no longer dominated by weight reads, rejected drafts waste real compute, and the benefit turns negative. **Confound:** vLLM 0.19 disables async scheduling (CPU/GPU overlap) whenever n-gram speculation is on (`Async scheduling not supported with ngram-based speculative decoding` in the log). So the table compares "n-gram without async scheduling" with "no speculation with async scheduling", and I can't say how much of any row is due to speculation alone. A baseline with `--no-async-scheduling` would separate the two. That was later measured on another workload: for the agent replay with Qwen3-14B-AWQ, turning async scheduling off cost only 0.07 ± 0.04 s of decode per call, and n-gram gained far more ([agent_serving.md](agent_serving.md)). A small model has shorter steps, so the cost can be larger here; the confound in this table remains. With greedy decoding, speculation is lossless by construction (the target model verifies every token), so it does not need the precision quality gate.

**Decision rule for this workload (Qwen2.5-3B, single RAG calls):** enable n-gram speculation only for a low-concurrency, latency-sensitive deployment (e.g., one interactive user per replica); keep it off for a throughput-oriented replica. A production system could switch it based on queue depth; vLLM does not do this automatically. For the 14B agent workload the answer is different: n-gram wins at both tested loads.

## 8. Scheduler admission: `--max-num-seqs`

Block-FP8 3B at 64 concurrent requests:

| max-num-seqs | out tok/s | TTFT p50 | TPOT p50 |
|---:|---:|---:|---:|
| default (256) | 2,214 | 451 ms | 26.9 ms |
| 16 | 1,131 | 11,079 ms | 13.2 ms |

Capping the running batch cuts per-token latency and throughput together. The excess requests wait inside vLLM, where nobody can see or shed them. That is why the gateway's admission control (`CHAT_MAX_INFLIGHT`, `docs/llm_serving_design.md` Task C8) is the better place for a concurrency limit: the queue is observable, and over-limit requests get a fast 503 instead of a multi-second wait. (The same experiment on the rejected online-FP8 configuration showed the same shape: TPOT 24.7 → 12.7 ms, TTFT p50 0.33 → 10.5 s.)

### 8.1 Choosing the gateway limit for Qwen3-8B-FP8 (FP8 KV)

A closed-loop benchmark at concurrency *C* is what a gateway with `CHAT_MAX_INFLIGHT = C` sends the engine, so a concurrency sweep measures each candidate limit directly (`scripts/qwen3_limit_sweep.sh`). The sweep uses the stock checkpoint with `--kv-cache-dtype fp8`: KV scale values change what is stored, not the work done, so timing matches the calibrated run (the 16 and 64 levels agree within 1%). `summarize_inference_bench.py` then recommends the highest-goodput level at which ≥ 95% of requests meet the SLO (TTFT ≤ 1 s and TPOT ≤ 50 ms).

| concurrency | out tok/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | goodput req/s | SLO attainment |
|---:|---:|---:|---:|---:|---:|
| 4 | 185 | 345 / 415 | 20.4 / 20.9 | 0.72 | 100% |
| **8** | 320 | 524 / 772 | 23.0 / 24.5 | **1.25** | **100%** |
| 12 | 437 | 683 / 1,137 | 24.8 / 26.4 | 1.53 | 89% |
| 16 | 535 | 734 / 1,493 | 26.9 / 29.2 | 1.86 | 89% |
| 24 | 677 | 846 / 2,226 | 32.2 / 34.6 | 2.09 | 79% |
| 32 | 787 | 867 / 2,942 | 37.3 / 39.7 | 2.33 | 76% |
| 40 | 865 | 881 / 3,606 | 42.6 / 45.0 | 2.39 | 71% |
| 48 | 930 | 910 / 4,365 | 47.7 / 50.4 | 2.38 | 66% |
| 56 | 979 | 919 / 5,156 | 53.2 / 55.7 | 0.53 | 14% |
| 64 | 1,024 | 929 / 5,909 | 58.5 / 60.8 | 0.34 | 8% |

**Two limits, two causes.**

* **TTFT tail binds first (above 8).** Every new request must prefill ~1.2k tokens on 16 SMs. Under chunked prefill those chunks share each step's 2,048-token budget with everyone's decode tokens, so a request that arrives while others are prefilling waits. The p50 stays under 1 s all the way to 64, but p99 crosses 1 s at 12 and reaches 5.9 s at 64. Throughput keeps rising, yet a growing share of users wait too long for the first token.
* **TPOT collapses after 48.** Each decode step reads the weights plus every running request's KV. At 56 the median step passes 50 ms and goodput falls off a cliff (2.38 → 0.53 req/s), even though tokens/s still rises.

**Decision.** For this model on this slice, with a strict SLO (≥ 95% of requests inside both limits), set **`CHAT_MAX_INFLIGHT=8` per replica**: 1.25 req/s of fully SLO-compliant traffic. Peak goodput (2.39 req/s at 40) is almost 2× higher but leaves 29% of requests over the TTFT limit. That choice belongs to the product: if a 1.5 s p99 first-token wait is acceptable, 16 works; 48 is the hard ceiling beyond which no SLO survives. Above the limit, the gateway answers 503 + `Retry-After` within `CHAT_QUEUE_TIMEOUT_S` instead of letting every user's latency degrade. More throughput at the same SLO needs more replicas, or a cheaper prefill: a larger `--max-num-batched-tokens` would trade TPOT for TTFT (not measured).

**Caveats.** At 8 streams the level contains only 32 requests in four bursts, so "100%" is weak evidence: with 0 misses in 32, the true miss rate can still be about 9% (95% bound), and closed-loop load hides bursts. Treat 8 as a starting value. The limit is per engine replica and assumes one LLM call per chat request with this prompt/output shape (~1.2k in, 256 out). IlliniGuide requests that end at a tool or fallback never reach vLLM, so the gateway limit is conservative for them. The gateway's own overhead is not in this measurement.

## 9. Interview notes

### Resume bullet (every number has an artifact)

> Benchmarked and optimized self-hosted vLLM serving on a 16 GB H200 MIG slice: built a load harness (TTFT/TPOT/goodput, KV/queue/preemption telemetry) plus a quality gate that caught vLLM's online FP8 path emitting garbage. Traced it to the loader overwriting layer biases, proved it with a one-line patch, and shipped an offline block-FP8 converter: 1.33× decode speed and 1.16× 64-stream throughput with answers close to BF16 (similarity 0.76). Prefix caching for the shared system prompt raised throughput 5.3×; n-gram speculation helped only at batch 1 (+34%).

### 60-second explanation

> “I treated the inference engine as the system under test. On a 16-gig H200 slice memory is the binding constraint, so I measured how precision, caching and scheduling change throughput and latency on an identical workload. My first FP8 run looked great, 1.46× faster, but I also ran every precision change through a quality gate on real RAG prompts, and that FP8 path was producing garbage. A throughput benchmark can't see that. I ruled out the GEMM kernel and CUDA graphs, then read the loader: it quantized the weights correctly but overwrote the already loaded biases with uninitialized memory. A one-condition patch proved it. For serving I wrote an offline block-wise FP8 converter in the same format Qwen3-FP8 uses. That version stays close to BF16 answers, 0.76 similarity, and gives 1.33× decode speed at batch 1 and 1.16× throughput at 64 streams, because decode is memory-bandwidth bound and FP8 halves the bytes per step. Prefix caching mattered even more: with a 2,600-token shared prompt, turning it on gave 5.3× throughput. And a small roofline model predicts decode latency within 10–17% for dense kernels, and it misses AWQ by 49%. I suspect AWQ's kernel there, but I have not profiled it.”

### Deep-dive questions

**Level 1 — foundations**

1. *Why is decode memory-bound but prefill compute-bound?*  
   Prefill processes all prompt tokens in one pass (matrix–matrix, high arithmetic intensity). Decode generates one token per sequence per step (matrix–vector at small batch): it must read every weight for very little math, so HBM bandwidth sets the speed. Evidence: TPOT tracked weight bytes (13.7 → 10.3 ms when FP8 cut them ~45%).
2. *What does KV cache store, and how big is it?*  
   Per token, per layer, the attention keys and values: `2 × layers × kv_heads × head_dim × bytes`. Qwen2.5-3B: 36 KiB (2 KV heads); Qwen3-8B: 144 KiB (8 KV heads, same 36 layers).
3. *What is continuous batching?*  
   The scheduler adds and removes sequences at every decode step instead of waiting for a whole batch to finish. Evidence: 1 → 64 streams raised BF16 throughput 26.6× while TPOT grew only 2.3×.

**Level 2 — normal interview**

4. *How did you know the FP8 speedup was real?*  
   The first time, it wasn't: the speed harness uses `ignore_eos` on synthetic text, so it counts tokens, not content. A separate gate compares greedy answers on 50 production RAG prompts against BF16 and checks that the answer names the course the question asked about. Online FP8 scored 0.025 similarity and 0% named, so it was rejected. Offline block FP8 scored 0.76 and 100%. The name check only catches garbage; it does not prove an answer is right.
5. *How did you find the cause?*  
   Changed one variable at a time with a 4-prompt check: swap the GEMM kernel (CUTLASS → torch), disable CUDA graphs and compile (`--enforce-eager`), load a pre-quantized checkpoint. Only the online path failed, whatever kernel consumed its output, so the fault is in the online weight quantization. The workaround is to quantize offline into a checkpoint format vLLM loads correctly. Then I read the loader. Biases are loaded normally, but when the last weight shard arrives the layer is "materialized" and every tensor is replaced with uninitialized memory. All 36 layers had wrong biases; a one-condition patch gave correct text.
6. *When does FP8 KV cache help, and what does calibration buy?*  
   It buys capacity, not speed, so it helps only when KV is the bottleneck. On Qwen3-8B at 64 streams it took the pool from 30,880 to 70,944 tokens, removed 82 preemptions, cut TTFT p50 from 3.8 to 0.93 s, and raised throughput 32%. On the 3B run, which used ≤ 25% of the pool, it changed nothing. Calibrated scales recovered part of the quality loss on Qwen2.5 (0.52 → 0.61 similarity to BF16) and almost none on Qwen3. FP8 is floating point, so a scale mostly fixes underflow and overflow, and Qwen3's per-head Q/K norm already keeps values in range.
7. *What happens when the KV cache is full?*  
   vLLM preempts running sequences (frees their blocks and recomputes them later) and queues new ones. Qwen3-8B at 64 streams: 100% KV, 82 preemptions, TTFT p50 3.8 s. Calibrated FP8 KV removed all of them; after that, TPOT (58 ms) became the limit, so the next lever is admission control, not more memory.

**Level 3 — tradeoffs, failure, scaling**

8. *How would you pick the gateway's concurrency limit?*  
   From a goodput sweep, not peak throughput (§8.1). For Qwen3-8B-FP8 I swept 4–64: TPOT only breaks after 48, but the TTFT tail breaks first, because new prefills queue behind decode on 16 SMs. p99 passes 1 s at 12. The highest level with ≥ 95% SLO attainment is 8, so `CHAT_MAX_INFLIGHT=8` per replica, and the gateway sheds the rest with 503 + Retry-After. Peak goodput sits at 40 but fails 29% of users, which is a product decision, not an engineering default.
9. *Your roofline fit used a point from the broken FP8 run. Why is that OK?*  
   With `ignore_eos` the broken run read the same FP8 bytes through the same kernel; wrong values don't change the bytes moved. It is valid for timing and invalid as a deliverable. The fit is still only two points, so the test is prediction on configurations not used to fit it: block-FP8 3B +10%, Qwen3-8B +17%, with AWQ (+49%) the explained outlier.
10. *Would these conclusions hold on a full H200?*  
   Directionally for decode (still bandwidth-bound), but not the magnitudes. 8× the SMs makes prefill much cheaper, so prefix caching's gain would shrink. 141 GB removes the memory pressure that made quantization mandatory here. The harness, gate and scripts run unchanged; only the numbers need re-measuring.

### Failure modes seen during this work

- **A fast wrong answer.** Online FP8 produced the best throughput of the whole study and unusable text. The speed harness cannot detect this by design; only the quality gate did. Every precision or kernel change now needs a gate result before its speed counts.
- **Bot challenge on a data source.** `catalog.illinois.edu` started returning an empty HTTP 202 to automated requests, so workload building silently produced zero courses and the next script ran on nothing. Fix: switched to the public Course Explorer API and made both scripts abort when the workload cannot be built.
- **Editing a running bash script** breaks it (bash reads scripts incrementally), so follow-up experiments live in separate scripts rather than being appended to a running one.
- **Defaults that move.** vLLM 0.19 turns on prefix caching and chunked prefill by default, and silently disables async scheduling under n-gram speculation. Every run records its flags and capacity lines, so these show up in the artifact.

### Student TODO (small, recommended)

Predict before you run: does online FP8 on vLLM 0.19.1 work for Qwen3-1.7B, and for Qwen2.5-0.5B? Write down why, then check with `python -m scripts.fp8_online_repro model --model <name>`. Hint: look for `bias` in the checkpoint's tensor names.

## 10. Reproduce

On an ICRN H200 slice, with the backend venv that has vLLM installed:

```bash
cd ~/IlliniGuide
nohup bash scripts/inference_matrix.sh   > /tmp/ig/matrix.log   2>&1 &   # BF16, prefix caching, AWQ, Qwen3 (+ rejected online FP8)
nohup bash scripts/spec_decode_matrix.sh > /tmp/ig/spec.log     2>&1 &   # §7 (after the matrix)
nohup bash scripts/fp8_block_matrix.sh   > /tmp/ig/fp8block.log 2>&1 &   # convert → quality gate → FP8 benchmarks
nohup bash scripts/kv_calibration_matrix.sh > /tmp/ig/kvcal.log 2>&1 &   # §3.3 calibrate KV scales → gate → Qwen3-8B benchmark
nohup bash scripts/qwen3_limit_sweep.sh   > /tmp/ig/sweep.log  2>&1 &   # §8.1 concurrency sweep (+ CONC=4,8,12 LABEL=...-low)
NOISE_FLOOR=1 bash scripts/quality_matrix.sh                             # same-config reruns
cd backend && .venv/bin/python -m scripts.summarize_inference_bench \
    ../artifacts/inference_bench --baseline q3b-bf16
```

Single-config quality check while debugging: `bash scripts/quick_answer_check.sh <label> <model> [vllm flags]`. Analytic capacity table for any model: `python -m scripts.capacity_model <config.json> --mem-gib 16`.
