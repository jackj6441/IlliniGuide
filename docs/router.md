# 多副本路由：把请求送到已有 KV cache 的副本

Status: Implemented（路由器、测试、kind 部署）；多副本的效果只在**模拟引擎**上测过，见第 4 节；真机双副本见第 5 节

## 1. 解决什么问题

一个 agent turn 平均调用 LLM 两次以上，每次都重发系统提示、工具定义和整段对话。单个 vLLM 靠 prefix caching 跳过这部分 prefill。
有了多个副本，普通负载均衡会把同一个对话的下一次调用送到没有这份 cache 的副本，prefill 重新算一遍，KV 也存两份。

**初学者解释**：每个副本像一个记得刚读过什么的助教。同一个学生的追问，找回同一个助教最快；但如果他前面排了长队，换一个人更好。

```text
agent loop -> router :9000 -> vLLM replica 1..n
                |  prefix_hashes(): tools + messages -> 每 512 字符一块的 hash 链
                |  pick(): 匹配块数最多的副本，但它的在途请求不能超过平均的 1.05 倍
                |  remember(): 记下这个副本现在大概有哪些块（LRU，有上限）
```

| 文件 | 负责什么 |
|---|---|
| `backend/router/policy.py` | 选副本；没有 HTTP，可以单独测试和仿真 |
| `backend/router/main.py` | 代理、重试、健康检查、DNS 发现、指标 |
| `backend/scripts/vllm_sim.py` | **模拟**的 vLLM：continuous batching、分块 prefill、KV 池、prefix cache、抢占 |
| `backend/scripts/router_sim.py` | 虚拟时间里比较策略，使用真实的策略代码和录下的 agent trace |
| `infra/k8s-vllm/` | vLLM、路由器、Prometheus、KEDA 的 manifests；`sim/` 用模拟引擎 |

## 2. 设计取舍

- **记忆是猜测。** 路由器看不到副本的 cache，只记得自己发过什么。猜错只损失时间，不影响正确性。更准的做法是订阅 vLLM 的 KV cache events，代价是多一条要维护的通道。
- **亲和性必须有上限。** 只看 cache，热门前缀会压垮一个副本。上限（bounded load）让它溢出到别处。
- **只在第一个响应字节之前重试。** vLLM 的流式响应先发 header 再做 prefill，所以看到 header 不算成功；拿到第一个字节后才算。之后再出错就如实报错，因为客户端已经收到一半答案。
- **客户端离开就取消上游请求**，包括还在 prefill 的时候，否则 GPU 在为没人看的答案工作。
- **一次慢响应不摘除副本**，连续 3 次失败才摘；连接被拒绝是确定的，立刻摘。恢复后清空对它的记忆，因为重启后 cache 是空的。
- **路由器只有一个 Pod。** 记忆在内存里，两个 Pod 各看到一半流量，匹配会变差。它重启后从流量里重新学。
- **为什么不用现成的**（vLLM production-stack、llm-d、NVIDIA Dynamo）：生产里应该用。这里自己写是为了能解释每一步，也没有新的依赖。

## 3. 仿真可信吗

模拟引擎的步长公式只用**一次**真机回放（repeat 0）拟合，另外两次用来检验。到达时间、停顿和 trace 完全相同，Qwen3-14B-AWQ，单副本，turn 延迟：

| repeat | sessions/s | 真机 p50 / p95 / ≤15 s | 仿真 p50 / p95 / ≤15 s |
|---|---:|---|---|
| 0（拟合用） | 0.2 | 9.0 / 15.2 s / 94% | 9.1 / 16.5 s / 90% |
| 0（拟合用） | 0.3 | 14.1 / 32.9 s / 54% | 16.9 / 32.2 s / 46% |
| 1 | 0.2 | 10.6 / 19.0 s / 74% | 13.3 / 22.8 s / 59% |
| 1 | 0.3 | 15.8 / 41.3 s / 44% | 21.9 / 54.8 s / 34% |
| 2 | 0.2 | 7.0 / 12.7 s / 96% | 6.7 / 13.1 s / 96% |
| 2 | 0.3 | 11.4 / 21.7 s / 70% | 13.6 / 31.4 s / 56% |

趋势对，绝对值最多差约 45%（repeat 2 的 p95），负载高时偏慢。所以仿真只用来**比较策略**，不用来报延迟。

## 4. 仿真结果（SIMULATED）

每副本 0.2 sessions/s，5 组到达序列，均值 ± 95% 区间：

| 副本 | 策略 | turn p50 | turn p95 | ≤15 s | prefix 命中 |
|---:|---|---:|---:|---:|---:|
| 2 | round-robin | 24.1 ± 11.5 s | 51 ± 15 s | 30 ± 21% | 55% |
| 2 | least-loaded | 18.0 ± 10.0 s | 38 ± 16 s | 46 ± 24% | 59% |
| 2 | **prefix** | 15.4 ± 8.0 s | 32 ± 15 s | 56 ± 25% | 63% |
| 4 | round-robin | 24.8 ± 8.6 s | 57 ± 17 s | 24 ± 16% | 52% |
| 4 | least-loaded | 18.4 ± 7.2 s | 40 ± 13 s | 40 ± 19% | 57% |
| 4 | **prefix** | 12.8 ± 1.3 s | 28 ± 2 s | 64 ± 8% | 65% |
| 8 | round-robin | 25.9 ± 4.7 s | 54 ± 9 s | 18 ± 9% | 51% |
| 8 | least-loaded | 17.0 ± 2.3 s | 37 ± 6 s | 40 ± 11% | 56% |
| 8 | **prefix** | 12.1 ± 0.7 s | 26 ± 2 s | **69 ± 5%** | 65% |

- 副本越多，round-robin 越差：一个对话碰巧回到原副本的概率是 1/n。前缀路由的命中率不随副本数下降。
- 每副本 0.3 sessions/s 时系统已过载（所有策略的达标率都 ≤ 3%），路由救不了容量不足。
- **第一版是错的。** 上限原来是 1.25：8 副本过载时它比 least-loaded 更慢（p50 87 s 对 65 s），因为最忙的副本比平均多 17% 负载。换一组到达序列调参后改为 1.05，再用第三组序列得到上表。我也试过“未命中块数 + 在途请求数”的打分策略，效果相同但多一个参数，所以没留。

完整表格：`artifacts/router/simulated_policies.md`。

## 5. 真机：同一块 GPU 上的两个副本

@@REAL@@

## 6. Kubernetes（kind，模拟引擎）

`scripts/k8s_vllm_test.sh`：开环 2 req/s 持续 130 秒，中途强制删除一个 vLLM Pod。

| 时间 | 事件 |
|---|---|
| 0 s | 1 个副本 |
| 25 s | 在途 24，KEDA 把目标改为 3 |
| 51 s | 3 个副本就绪（含模拟的 20 s 加载） |
| 89 s | 强制删除一个 Pod；1 个请求自动重试到别的副本 |
| 176 s | 负载结束后缩回 1 |

266 个请求，0 失败。延迟数字没有意义（笔记本 CPU 上的模拟引擎），所以不列。更早一次更重的测试（3 req/s，机器 CPU 过载）里 393 个请求失败了 9 个，原因见下。

跑起来才发现的三个错误，只看 YAML 都看不出来：

1. KEDA 在自己的 namespace 里解析不了 `prometheus`，查询一直失败。fallback 让它保持 2 个副本，看起来像正常扩容。改用完整域名，测试脚本现在检查 fallback 状态。
2. 扩容指标原来来自引擎。引擎卡住时指标消失，求和变成 0，HPA 在故障中途缩容。改为路由器的在途数，并把“没有数据”当作故障。
3. 机器过载时所有健康检查一起超时，路由器直接回 503。现在所有副本都不健康时仍然试一下（Envoy 叫 panic mode）。

**没有验证的部分**：GPU 节点、`nvidia.com/gpu` 调度、真实镜像和模型加载时间。

几个容易被问到的选择：

| 选择 | 原因 |
|---|---|
| 按在途请求数扩容，不按 GPU 利用率 | 只有一个请求时 GPU 利用率也接近 100%；只看 waiting 则用户已经在等了才扩 |
| 在途数取自路由器，不取自引擎 | 第一次测试里引擎卡住，指标消失，求和变成 0，HPA 在故障中途从 4 缩到 1 |
| headless Service + 路由器自己选 | 普通 Service 按连接随机分，无法利用 cache |
| `maxSurge: 0` | GPU 节点通常没有空位放多余的副本 |
| preStop sleep 60 s | DNS 结果最多缓存 30 s，这期间还会有新请求 |
| startupProbe 最长 20 分钟 | 模型加载要几分钟，livenessProbe 不能在此期间重启它 |
| scale-down 窗口 10 分钟 | 新副本要重新加载模型，而且 cache 是空的 |

## 7. 怎么运行

```bash
cd backend && ROUTER_REPLICAS=http://localhost:8000,http://localhost:8100 .venv/bin/uvicorn --factory router.main:create_app --port 9000
```

```bash
cd backend && .venv/bin/python -m pytest -q tests/test_vllm_router.py tests/test_vllm_sim.py tests/test_router_sim.py
```

后端只需把 `VLLM_BASE_URL` 指向路由器。`ROUTER_CAPACITY_BLOCKS` 设为单副本 KV tokens / 128，记得太多会去追已经被淘汰的 cache。

## Interview Notes

### Resume bullet

见 [README](../README.md) 的 “Resume bullets”。要写明 simulated。

### 60-second explanation

> "One vLLM engine reuses the KV cache of a shared prefix, but with several replicas a normal load balancer sends the next call of the same conversation somewhere else. I wrote a small router that hashes the prompt in blocks, remembers which blocks it sent to which replica, and prefers the longest match as long as that replica isn't above 1.05 times its fair share. I tested policies on a simulated engine fitted to one replay on a real H200 slice and checked against others. My first bound, 1.25, was actually worse than least-loaded under overload, because it skewed the load. That taught me that cache affinity and load balance have to be traded explicitly."

### Deep-dive questions

1. *(L1) prefix cache 存的是什么？*
   Answer: 每个 token 的 K、V 张量，按 16 个 token 一块存，用“这块内容 + 前面所有块”的 hash 查找，所以只有从头开始完全相同的部分能复用。
2. *(L2) 为什么不用 session id 做 sticky routing？*
   Answer: 简单而且常常够用，但它不知道不同会话也共享系统提示，会话长短不同会造成倾斜，副本消失时整个会话要重新分配。hash 链把这些统一处理。
3. *(L2) 路由器的记忆和真实 cache 不一致怎么办？*
   Answer: 只会多算 prefill。记忆的容量按副本的 KV 大小设定，并用同样的“末尾块先淘汰”顺序，让两者接近。
4. *(L3) 负载过高时前缀路由为什么可能有害？*
   Answer: 省下的 prefill 是有限的，排队时间没有上限。倾斜 17% 时最忙的副本先进入抢占，它的 cache 也被挤掉，命中率优势同时消失。
5. *(L3) 路由器挂了怎么办？*
   Answer: 新 Pod 就绪前没有 LLM 服务，应用退回规则引擎的回答；新路由器的记忆是空的，开头像 least-loaded。要高可用就放两个，并按 session hash 把流量固定到其中一个。

### Failure modes

- 审查发现第一版在收到 header 后就认为成功，副本在 prefill 中途崩溃时请求会丢；现在等第一个字节。
- 客户端在第一个 chunk 之前断开时，generator 从未启动，它的 `finally` 不会执行，在途计数永远多 1。释放现在放在 response 对象里。

### Student TODO

用 `python -m scripts.router_sim <trace> --policies prefix:1.0,prefix:1.05,prefix:2` 预测再验证：上限为 1.0 时命中率会降多少，为什么不会降到 round-robin 的水平？
