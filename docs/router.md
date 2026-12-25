# 多副本路由：把请求送到已有 KV cache 的副本

Status: Implemented（路由器、测试、kind 部署）；多副本的效果只在**模拟引擎**上测过，见第 4 节；真机双副本见第 5 节，单副本的过载保护在真机上测过，见第 8 节

## English summary

A small router in front of several vLLM replicas. It hashes each prompt in 512-character blocks, remembers which blocks it sent where, and prefers the replica with the longest match unless that replica is above 1.05 times its fair share.

- **Simulated, 8 replicas:** 82% of agent turns finish within 15 s, against 62% for least-loaded and 42% for round-robin (5 paired runs, +20 ± 3 points). The step-time model is fitted to one GPU replay. Nine later 5-minute replays were predicted with a median error of at most 14%; under overload p95 is overestimated by about 26%.
- **Real, 2 replicas sharing one H200 slice:** cache hit rate 67 / 73 / 76% (round-robin / least-loaded / prefix; simulated 67 / 71 / 75%). Prefix routing and least-loaded had the same latency within the noise: p50 −0.6 ± 0.8 s.
- **With n-gram speculation on**, as deployed, the gain at that load is +9 ± 3 points (87 to 96%). Read as capacity, with 85% of turns within 15 s, the same replicas carry about a third more sessions (0.28 against 0.21 per second and replica).
- **Against existing routers** (their rules re-implemented in the same simulation): equal to production-stack's `loadaware`, slightly ahead of llm-d's default weights. End to end against the official `vllm-router` (simulated engines), its defaults put 46% of turns within 15 s against 95%, since they balance only above a gap of 64 requests. With that threshold lowered (one guess) it is 2 ± 1 points behind at the lower load and 7 ± 3 at the higher one, where this router was tuned and that one was not. Use one of those in production; this one exists to be understood.
- **On traffic that is not mine** (two public Mooncake traces, prompts up to 126k tokens, simulated whole H200s): counting requests is not enough. A new policy that counts uncached tokens carries 12 ± 5% and 5 ± 4% more load than mine, as much as llm-d's weights, and lowers the p99 of the first token from 7.4 s to 4.5 and 3.7 s. On my own traffic the two are equal. Its first version won on the public traces and collapsed on mine. The gain depends on the assumed GPU: with twice the prefill speed the capacity is the same within the noise (4 ± 5% and 2 ± 3%). Past capacity the new policy is worse.
- **When it does not help:** under overload, with few replicas, or when prefill is cheap (+3 points at twice the prefill speed, 4 replicas).
- **Hung engine:** when vLLM hangs, `/health` still answers 200, so the router watches for tokens instead. In kind with simulated engines it took the hung replica out after 23 s, a liveness probe restarted the pod after about 2.5 minutes, and 1 of 261 requests failed. The replica must produce a token before it gets traffic again.
- **Canary:** a share of the agent turns goes to a new vLLM version, compared with the old one over the same minutes by a binomial test. A review showed that my first windows did not cover the same minutes: after a load peak they stopped up to 100% of equally good versions, now 0% (300 simulated rollouts per case). With simulated engines a version that fails 30% of its requests was stopped within 13 s and a hung one after 23 s; an equally good one was kept, also while one client repeated a bad request 116 times. A version so slow that clients give up took 88 s. It cannot see answers that are fast and wrong.
- **Overload:** above 10 requests per replica the router refuses *new* agent turns at once, and the app uses its rules engine; later calls of a turn are never refused. On one real replica at 0.3 sessions/s, more than it can hold, turns answered by the model within 15 s rose from 25% to 72% (simulated beforehand: 26 to 75%); with several replicas this is only simulated.
- **Kubernetes:** scaling, a killed pod and lost metrics were tested the same way. With two router pods, killing one with `kill -9` (8 requests in flight) and a rolling update lost 0 of 1,797 calls, because the client chooses its pod by conversation and retries what has not answered yet.
- **Method:** the real routing code runs against a step-by-step model of vLLM's scheduler and prefix cache, on recorded agent traffic; every policy gets the same arrivals.
- **Limits:** the 8-replica gain is simulated only. No multi-GPU machine and no Kubernetes GPU node was available, and there is no production traffic. The two real replicas ran a smaller model (Qwen3-4B) at another load.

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
- **只在第一个响应字节之前重试，而且最多再试一次。** 连接被拒绝可以随便换副本；但请求一旦可能到达引擎，就要假设是它让引擎崩溃的。没有上限时，一个有毒的请求会依次打垮所有副本（审查用 4 个模拟引擎复现了）。 vLLM 的流式响应先发 header 再做 prefill，所以看到 header 不算成功；拿到第一个字节后才算。之后再出错就如实报错，因为客户端已经收到一半答案。
- **客户端离开就取消上游请求**，包括还在 prefill 的时候，否则 GPU 在为没人看的答案工作。
- **有活却不出字节的副本要摘除**，即使 `/health` 是 200（见 Q7）。如果只剩它一个，仍然每次试一下：它可能已经恢复，直接回 503 帮不了任何人。
- **一次慢响应不摘除副本**，连续 3 次失败才摘；连接被拒绝是确定的，立刻摘。请求失败和健康检查失败**分开计数**：否则每 2 秒一次成功的 `/health` 会把请求失败清零，坏副本永远留在里面。因请求失败被摘的副本冷却 10 秒，然后要先答出路由器自己发的一个 token 才放回，不拿用户的请求去试。恢复后清空对它的记忆，因为重启后 cache 是空的。
- **默认只有一个路由器 Pod。** 记忆在内存里，两个 Pod 各看到一半流量，收益几乎消失，除非客户端按对话固定选 Pod（见第 4 节，应用已经支持）。单个 Pod 重启后从流量里重新学；这几秒里应用用规则引擎回答。
- **为什么不用现成的**（vLLM production-stack、llm-d、NVIDIA Dynamo）：生产里应该用。这里自己写是为了能解释每一步，也没有新的依赖。选副本的效果和它们最好的策略一样，见第 4 节。

## 3. 仿真可信吗

模拟引擎的步长公式只用**一次**真机回放（repeat 0）拟合，另外两次用来检验。到达时间、停顿和 trace 完全相同，Qwen3-14B-AWQ，单副本，turn 延迟：

| repeat | sessions/s | 真机 p50 / p95 / ≤15 s | 仿真 p50 / p95 / ≤15 s |
|---|---:|---|---|
| 0（拟合用） | 0.2 | 9.0 / 15.1 s / 94% | 8.6 / 15.5 s / 94% |
| 0（拟合用） | 0.3 | 13.9 / 30.8 s / 54% | 14.4 / 33.2 s / 54% |
| 1 | 0.2 | 10.5 / 18.9 s / 74% | 10.5 / 18.2 s / 76% |
| 1 | 0.3 | 15.5 / 40.1 s / 44% | 16.3 / 42.3 s / 46% |
| 2 | 0.2 | 6.9 / 12.6 s / 96% | 6.8 / 12.0 s / 100% |
| 2 | 0.3 | 11.5 / 21.5 s / 70% | 10.8 / 22.9 s / 63% |

没有参与拟合的回放上，p50 和 p95 的误差都在 7% 以内，达标率最多差 7 个百分点。这两次没有用来拟合参数，但我在修正模拟器时看过它们，所以不是严格的盲测。

**后来补了一次盲测。** 参数不动，在 9 次 5 分钟的 GPU 回放完成之前（前 4 次刚跑完，还没有用来改任何东西）写下预测，3 次重复的平均误差：

| sessions/s | p50 | p95 | ≤15 s |
|---:|---:|---:|---:|
| 0.2 | −3% | +1% | +2 点 |
| 0.25 | +3% | +5% | −1 点 |
| 0.3（过载） | +11% | +26% | −2 点 |

单次最大误差：p50 14%，p95 37%（过载时）。所以没过载时仿真可信；过载时它偏悲观，p95 只能看策略之间的差，不能当绝对值。逐次对比：[steady_validation.md](../artifacts/router/steady_validation.md)。

**第一版差得多（最多 45%）。** 外部视角的审查要求我拿命中率对比，才发现原因：我假设 4 个字符是一个 token，而这份 trace 是 3.6 个，所以每个 prompt 尾部有一截永远不会命中，prefill 被高估。同一次审查还指出，模拟器会在发生抢占的同一步接纳新请求，而 vLLM 不会。第三次审查又发现，vLLM 有**两个**等待队列，需要语法约束的请求（`tool_choice: required`，也就是每个 turn 的首次调用）总是先被看到，而模拟器只有一个；补上后上表几乎不变，因为只有排队时才有区别。现在引擎按 32 token 一块缓存，路由器仍按 512 字符一块猜，两者的误差也在仿真里。

路由通过 prefix 命中起作用，所以命中也要对得上：0.2 sessions/s 时真机 75–77%，仿真 74–76%。0.3 时 vLLM 的计数器有偏（见 [vllm_internals.md](vllm_internals.md) §2），不能直接比。两个副本的真机命中率见第 5 节，更多副本没有真机数据。

## 4. 仿真结果（SIMULATED）

每次 600 秒，5 组新的到达序列，均值 ± 95% 区间。最后一列是和 least-loaded 在**同一组到达**上的差，结论看这一列。

每副本 0.2 sessions/s：

| 副本 | 策略 | turn p50 | turn p95 | ≤15 s | prefix 命中 | 达标率差 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | round-robin | 13.3 s | 33 s | 59% | 67% | −11 ± 6 点 |
| 2 | least-loaded | 11.6 s | 26 s | 70% | 71% | |
| 2 | **prefix** | 10.4 s | 22 s | 78% | 75% | **+8 ± 3 点** |
| 4 | round-robin | 16.5 s | 42 s | 45% | 62% | −19 ± 8 点 |
| 4 | least-loaded | 12.8 s | 27 s | 64% | 68% | |
| 4 | **prefix** | 10.5 s | 22 s | 79% | 75% | **+16 ± 4 点** |
| 8 | round-robin | 16.9 s | 39 s | 42% | 59% | −20 ± 3 点 |
| 8 | least-loaded | 13.2 s | 28 s | 62% | 65% | |
| 8 | **prefix** | 10.0 s | 21 s | **82%** | 75% | **+20 ± 3 点** |

- 副本越多，普通负载均衡的命中率越低（round-robin 67 → 59%），因为一个对话碰巧回到原副本的概率是 1/n。前缀路由保持 75%，和单副本一样。
- 0.2 sessions/s 时，路由器自己估计的命中率和引擎的实际值只差 0–2 个百分点；过载时它高估最多 6 点（完整表格里有）。
- **过载时救不了。** 每副本 0.3 sessions/s、持续 600 秒时队列一直在涨，最好的策略也只有 17–21% 达标，应该扩容。第 3 节里同样负载的单副本达标率更高，是因为那里只跑 120 秒。
- **收益取决于 prefill 有多贵。** 4 副本时，prefill 速度减半（1,300 tok/s），达标率 4 → 15%；加倍（5,200 tok/s）只有 89 → 92%。大 GPU、短 prompt 的场景不值得为路由增加复杂度。
- **上限必须紧。** 另一组到达序列上比较过 1.05、1.25 和 2：8 副本过载时，1.25 让最忙的副本多 16% 负载，p50 比 least-loaded **慢** 16 秒；设为 2 则请求挤在一半的副本上，完全不可用。

完整表格和调参记录：[simulated_policies.md](../artifacts/router/simulated_policies.md)。

### 开了 n-gram 以后，路由还值得吗

上表的引擎是默认配置，但部署开了 n-gram 和 `--max-num-seqs 32`，两个收益不能直接相加。所以重新拟合：KV 32,368 tokens，每步 20 ms。在同样的到达序列上，三档负载的达标率是仿真 96 / 75 / 25%，真机 99 / 77 / 28%。然后放大到 8 副本：

| 每副本新会话/秒 | least-loaded，≤15 s | prefix，≤15 s | 差 |
|---:|---:|---:|---:|
| 0.20 | 87% | 96% | +9 ± 3 点 |
| 0.22 | 83% | 95% | +12 ± 1 点 |
| 0.24 | 70% | 92% | +21 ± 6 点 |
| 0.26 | 48% | 87% | +39 ± 18 点 |
| 0.28 | 35% | 85% | +50 ± 18 点 |
| 0.30 | 15% | 78% | +63 ± 4 点 |

- **怎么读：看同样达标率下能接多少会话，不看同样负载下差多少点。** 以 85% 为准，least-loaded 到约 0.21/s，prefix 到 0.28/s，**同样的卡多接约三分之一**。63 点那一行是 least-loaded 已经崩溃的负载，单独报它会夸大收益。
- 结果对每步时间敏感：接受率低的流量每步更慢，两种策略都会更早崩溃，方向不变。

完整表格：[ngram_engine_simulated.md](../artifacts/router/ngram_engine_simulated.md)。

### 路由器自己要高可用怎么办

一个 Pod 是单点。仿真 8 个 vLLM 副本，≤15 s：

| 路由器 Pod | 请求怎么选 Pod | 0.2/s，默认引擎 | 0.3/s，部署的引擎 |
|---:|---|---:|---:|
| 1 | – | 82% | 78% |
| 2 | 随机（普通 Service） | 66% | 20% |
| 3 | 随机 | 58% | 12% |
| 2 | **按对话固定** | 81% | 77% |
| 3 | 按对话固定 | 81% | 77% |

- 直接把 `replicas` 改成 2 比不加还差：每个 Pod 只记得一半的请求，后续调用有一半机会找错副本。
- 我先试了不共享状态的办法：记忆分不出高下时，按对话的 hash 选副本，让两个 Pod 得出同样的答案。只补回一小部分（66% → 70%），所以没有保留。
- 按对话固定入口就够了：每个 Pod 只看到一半的负载，但各自分得均匀，加起来也均匀。
- Status: 固定入口和两个 Pod 的部署都是 **Implemented**，在 kind 里用模拟引擎测过（CI 里也跑）。默认清单仍是一个 Pod，因为不经过本项目应用的客户端用两个 Pod 反而更差。

**怎么固定**：由应用自己选 Pod（[router_entry.py](../backend/app/services/llm/router_entry.py)）。它从 headless Service 拿到所有就绪 Pod 的地址，对“到第一个用户问题为止的消息 + Pod 地址”算 hash，取最大的那个（rendezvous hashing）。

| 决定 | 原因 |
|---|---|
| 应用选，不加一层代理 | 对话在 JSON body 里，普通代理看不到；多一层代理又多一个会坏的东西 |
| rendezvous hash，不用 `hash % n` | 少一个 Pod 时，只有它的对话要搬家，其他对话不动 |
| **连不上**就避开 10 秒，重试走另一个 Pod，流式也一样 | readiness 探针失败前，DNS 还会列出已经死掉的 Pod |
| 连上以后才断开，先在**原来的** Pod 重试 | 引擎中途崩溃或 keep-alive 正好到期，看起来也是断开，路由器却是好的。真死了，这次重试会连不上，再换 |
| 收到 429 或 5xx **不换** Pod | 那是引擎的问题，换路由器没用，还会丢掉它的记忆 |
| DNS 查不到就用原来的地址 | 选不了 Pod 只是慢一点，不应该让请求失败 |

验证：本机起两个真实的路由器进程和两个模拟引擎，40 个 turn 进行到一半时 `kill -9` 一个路由器，全部 360 次非流式调用都成功（[router_entry_drill.py](../backend/scripts/router_entry_drill.py)）。

限制：

- 演练没有覆盖整台机器失联。那时已经发出的请求要等 30 秒超时，不会重试，熔断器也会记一次失败；新连接 5 秒连不上才会换 Pod。
- 流已经输出一部分才断，不会重试：应用保留已显示的部分，并说明回答不完整。
- 固定的单位其实是一个 turn：应用从第二个 turn 起，第一个问题的写法不同，所以一段对话在第一、二个 turn 之间可能换一次 Pod。仿真用同样的 key，数字里已包含这一点。
- 只有本项目的应用会这样选，其他客户端走普通 Service 仍是随机。
- 金丝雀的失败统计也是每个 Pod 各算各的，发现坏版本需要的总请求数约为两倍。

开两个 Pod 要改两处：清单里加上组件 [two-routers](../infra/k8s-vllm/two-routers/kustomization.yaml)（2 个 Pod、尽量分在不同节点、PodDisruptionBudget），以及应用的 `VLLM_ROUTER_PODS=vllm-router-pods.vllm:9000`。

**在 kind 里测**（`scripts/k8s_routers_test.sh`，两个模拟引擎，应用真实的 LLM client，每秒 4 个新 turn，每个 turn 3 次非流式调用，共 150 秒）：

| 时间 | 事件 | 失败的调用 |
|---|---|---:|
| 30 s | 从节点上 `kill -9` 一个路由器，当时它有 8 个请求在途 | 0 |
| 75 s | 滚动更新两个路由器，5 秒完成 | 0 |
| 全程 | 1,797 次调用 | **0** |

为什么在途的请求也没丢：调用是非流式的，应用还没收到任何字节，连接一断就可以安全重试。流式回答在这时会断掉。第一版测试用 `kubectl delete pod --force`，也是 0 失败，但那不算崩溃：路由器还能收到 SIGTERM。所以改成从节点上发 SIGKILL。原始记录：[run.txt](../artifacts/router/k8s_routers_simulated/run.txt)。

**挂掉一个会怎样**（仿真，部署的引擎，共 8 副本，总上限 10；被拒绝的 turn 算不达标）：

| 每副本负载 | 路由器 Pod | 正在转发、会断掉的请求 | 之后一分钟的达标率变化 | 这一分钟里被拒绝 |
|---:|---:|---:|---:|---:|
| 0.2/s | 1（立刻重启，记忆为空） | 31 | −0.3 ± 0.6 点 | 0% → 0% |
| 0.2/s | 2 | 17 | −0.2 ± 1.1 点 | 0% → 0.5% |
| 0.2/s | 3 | 11 | +0.3 ± 0.5 点 | 0% → 0% |
| 0.26/s | 1（立刻重启，记忆为空） | 61 | −0.4 ± 0.7 点 | 0.6% → 0.5% |
| 0.26/s | 2 | 31 | **−2.8 ± 1.7 点** | 1.1% → 5.7% |
| 0.26/s | 3 | 19 | −1.0 ± 1.6 点 | 0.3% → 2.2% |

- 丢掉记忆几乎没有代价：引擎里的 cache 还在，路由器从新请求里很快重新学会，所以不值得为此把记忆放进 Redis。**主要代价是正在转发的请求。**
- 接近满载时，两个 Pod 挂一个还会多拒绝一些新 turn：剩下的那个要约 10 秒（仿真的假设）才知道同伴没了，这之前只按一半的上限接活。
- 单个 Pod 的那两行偏乐观：真实的重启需要几秒，那段时间完全没有 LLM，这里没有仿真。
- 第一版的表没有开过载上限，结论写成“没有影响”。评审指出推荐配置是开着上限的，重跑后才看到这个代价。完整表格：[router_loss_simulated.md](../artifacts/router/router_loss_simulated.md)。

重现：在第 9 节的命令后面加 `--routers 2`，再加 `--sticky`。

### 和现成路由器的策略比

规则照着源码重写（[other_routers.py](../backend/scripts/other_routers.py)），放进同一个仿真，8 副本，≤15 s：

| 策略 | 0.2/s，默认引擎 | 0.2/s，部署的引擎 | 0.3/s，部署的引擎 |
|---|---:|---:|---:|
| least-loaded | 62% | 87% | 15% |
| 按会话固定（production-stack `session`） | 70% | 91% | 43% |
| llm-d v1.1.0 默认：2×队列 + 2×空闲 KV + 3×前缀 | 77% | 91% | 74% |
| production-stack 0.1.14 `loadaware` 的公式：匹配比例 − 相对负载 | 82% | 96% | 79% |
| **本项目：最长匹配，负载不超过平均的 1.05 倍** | 82% | 96% | 78% |
| production-stack `prefixaware`，默认参数 | 0% | 0% | 0% |

- **我的策略不比它们好，和最好的一样。** 三种规则都在做同一件事：用 cache，但不让负载倾斜。所以生产里应该用现成的，它们还有我没有的功能（KV 事件、LoRA、流控）。
- llm-d 的默认权重在这里稍弱，是因为队列为空时它只看 KV 使用率，最忙的副本多 13–29% 负载。它的权重可以调，我没有调。
- **`prefixaware` 用默认参数会垮**：它选最长匹配，不看负载。所有请求共享系统提示，所以第一个副本永远匹配得最长，8 个副本只用了 1 个。它有 `--prefix-min-match-length` 来避免这个问题，默认是 0。
- 局限：只比选副本的公式。llm-d 的队列和 KV 直接从引擎读，没有真实指标的延迟，这对它有利。`loadaware` 在这里用的是我的路由器的记忆；真正的 production-stack 要部署 LMCache controller 才知道谁有 cache，还要对每个请求调用引擎的 `/tokenize`，查不到时退回按会话或 QPS。这些成本没有算进去。

完整表格：[other_routers_simulated.md](../artifacts/router/other_routers_simulated.md)。

### 换成别人的流量还成立吗（SIMULATED）

上面所有结论都来自我自己的一份流量：prompt 长度很接近（中位数 3.1k，p95 4.5k tokens），所以“一个请求”是公平的负载单位。评审问：换一份流量呢？我用 Mooncake 公开的两份真实 trace 检验，prompt 从几百到 126k tokens。先把预测提交进 git，每个策略都在第 0 段上调参，在第 1–5 段上报告。

8 副本，假设每个副本是整块 H200；容量 = 90% 的请求在 5 秒内拿到首 token 时的负载，以录制时的速率为 1：

| 策略 | conversation：容量 | 首 token p99（3 倍负载） | toolagent：容量 | 首 token p99（3.5 倍负载） |
|---|---:|---:|---:|---:|
| round-robin | 2.57，−27 ± 6% | 12.7 s | 2.63，−33 ± 2% | 26.1 s |
| least-loaded | 3.02，−15 ± 2% | 8.8 s | 3.43，−12 ± 3% | 9.4 s |
| **现在部署的 `prefix`** | 3.54 | 7.4 s | 3.92 | 7.4 s |
| production-stack `loadaware` 的公式 | 3.53，−0 ± 3% | 7.6 s | 3.94，+1 ± 3% | 7.2 s |
| llm-d 默认权重 | 3.93，+11 ± 5% | 6.3 s | 4.11，+5 ± 4% | 6.2 s |
| **新的 `work`** | 3.97，+12 ± 5% | **4.5 s** | 4.11，+5 ± 4% | **3.7 s** |

- **按请求数均衡在这里不够。** 一个 8 万 token 的 prompt 和一个 1 千 token 的都算 1 个请求，短请求会排在长 prefill 后面。
- **`work` 算的是工作量：** 副本上还没出首字节的未命中 prompt，加上这个请求在那里缺的部分 × 8，再加每个在途请求 3,000 tokens，选最小的。乘 8 是因为未命中不只让自己多算一次，还会在另一个副本里多占一份 cache。
- **第一版 `work` 是个教训。** 它没有“在途请求”这一项，在公开 trace 上同样好，在我自己的流量上却完全垮掉：按时完成 0%，而 `prefix` 是 96%。我的 prefill 很短，瓶颈是 decode 和 KV，所以“待算的工作”总是接近 0，请求全堆到有 cache 的副本上。只在一份流量上评估，不管是谁的流量，都会选错。
- **加上这一项以后，在我的流量上和 `prefix` 相同**（0.2/s 96% 对 96%，0.3/s 79% 对 78%）。所以部署仍用在真机上测过的 `prefix`；prompt 长短差别大时设 `ROUTER_POLICY=work`。
- **换假设：** KV 只有 20 万 tokens 时，优势是 11 ± 5% 和 2 ± 1%；prefill 只有一半快时，是 77 ± 5% 和 36 ± 8%；**快一倍时只剩 4 ± 5% 和 2 ± 3%，分不出来**（p99 仍更低）。prefill 越贵，越要数 token。
- **换目标：** 上面要求 90% 按时。要求 80% 时优势是 4% 和 2%，要求 95% 时是 32% 和 15%。
- **超过容量以后 `work` 更差：** 4.5 倍负载时按时的比例，conversation 是 21% 对 `prefix` 的 33%，toolagent 是 46% 对 61%。所以它要和过载上限一起用；这组仿真没有开上限。
- 局限：整块 H200 的速度是按切片推算的，没有测过。请求按录制的时间到达，不等上一轮回答。非流式请求要到整段回答结束才有首字节，它的 prefill 会一直算作“待算”。

完整表格、预测和复现方法：[public_traces_simulated](../artifacts/router/public_traces_simulated/README.md)。

### 和官方路由器端到端对比（SIMULATED 引擎）

上一节只比公式。这里把官方的 [vLLM router](https://github.com/vllm-project/router)（`vllm-router` 0.1.18.1，Rust）和我的路由器都作为真实进程运行，走 HTTP，后面是同样的 4 个模拟引擎，请求的到达时间也完全相同。

| 路由器 | 15 秒内完成，共 0.8 会话/秒 | 共 1.04 会话/秒 | 和我的差多少（个点） |
|---|---:|---:|---:|
| 官方，默认参数 | 46 ± 7% | 35 ± 18% | −49 ± 8 / −52 ± 17 |
| 官方，均衡阈值调小 | 93 ± 2% | 80 ± 8% | −2 ± 1 / −7 ± 3 |
| 我的，least-loaded | 91 ± 3% | 71 ± 13% | −4 ± 1 / −16 ± 7 |
| 我的，前缀 + 有界负载 | 95 ± 2% | 87 ± 5% | – |
| 同上，再跑一遍 | 95 ± 2% | 87 ± 5% | +0 ± 0 / −0 ± 1 |

每组 5 次，每次 300 秒。每台机器都跑全部路由器，请求到达时间相同。最后一行是误差参照（A/A test）：两个完全一样的路由器只差 1 个点以内，所以上面的差距不是机器造成的。

- **默认参数为什么差：** `cache_aware` 先选前缀匹配最多的副本，只有两个副本的在途请求相差超过 64 时才改看负载。我们所有请求共享同一段 system prompt，所以请求会堆在一个副本上：最忙的副本拿到 39% 的 prompt，平均应是 25%。它的 KV 先满，后来的请求排队，低负载时约四分之一的 turn 等了 30 秒还没有收到一个字节。它自己的指标显示，第一次运行的 2,793 次决策里只有 83 次是按负载分的。这个默认值适合大得多的流量，不是 bug。
- **调小阈值以后接近，但没有追平：** 只改 `--balance-abs-threshold 1 --balance-rel-threshold 1.1`，高负载时仍差 7 ± 3 个点。我的参数是在同一类流量上调的，它的只猜了一次，所以这不能说明我的算法更好。

**一个引擎出故障时**（第 40 秒开始坏，没有 probe 重启它，每种 3 次，每次约 160 个 turn）：

| 故障 | 我的，失败的 turn | 官方（调小阈值），失败的 turn | 说明 |
|---|---:|---:|---|
| 卡住，`/health` 仍是 200 | 1, 2, 4 | 13, 11, 14 | 我的看有没有字节返回；官方到测试结束还在往那里发 |
| 进程崩溃 | 2, 2, 4 | 2, 1, 5 | 一样，都是当时正在处理的请求 |
| 每个请求都返回 500 | 0, 0, 0 | 1, 21, 3 | 两边都会换一个副本重试；官方也会用用户的请求去试坏副本 |
| 返回 200，然后只有错误事件 | 4, 3, 3 | 99, 78, 96 | 官方在收到响应头时就记成功（源码 `router.rs` 的 `record_outcome`），之后流里的错误不算；坏副本总是空闲，所以吸走很多请求 |
| 慢 5 倍 | 0, 0, 0 | 0, 0, 0 | 都没有失败，也都没有识别出慢副本；按时完成率相同（91–93%） |

- **对比找出了我的一个弱点，已经改掉：** 原来 500 和错误事件两行，我失败 11–16 个，一直持续到测试结束。副本被摘掉 10 秒后，路由器用下一个真实请求去试它，每次试探就牺牲一个用户。现在副本要先答出路由器自己发的一个 token（流式，所以也看得到流里的错误），才能再接用户的请求；失败只剩摘掉之前的 3–5 个。后来又加了一条：首字节之前的 500 换一个副本再试一次（最多一次）。vLLM 的引擎进程死掉时返回的就是 500（`EngineDeadError`）。但重试也带来新的风险，见 Q19。这样 500 一行变成 0；流里的错误已经发出 200，不能重试，仍是 3–5 个。
- **结论：** 生产里可以用官方路由器，但要调小均衡阈值，再配一个会生成 token 的 liveness probe（它会重启卡住的引擎；这个测试里没有 probe）。官方也在做类似的检查，还没合并：[router#367](https://github.com/vllm-project/router/pull/367)。
- 局限：引擎是模拟的。数据：[official_router_simulated](../artifacts/router/official_router_simulated/README.md)。

### 路由器自己要花多少

vLLM 默认每个 token 发一个 SSE 事件，路由器每个都要转发，所以负载要按**每秒 token 数**算，不是请求数。用几乎不花时间的假服务器测（GitHub 的 4 核虚拟机）：

| token/秒 | 我的：首 token 多花，p50 | 首 token p99 | CPU 核 | 官方（Rust）：多花，p50 | p99 | CPU 核 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,920 | 2 ms | 6 ms | 0.21 | 1 ms | 2 ms | 0.09 |
| 5,760 | 4 ms | 23 ms | 0.64 | 1 ms | 2 ms | 0.26 |
| 7,680 | 8 ms | 104 ms | 0.83 | 1 ms | 2 ms | 0.32 |
| 11,520 | **2.5 s** | 4.9 s | 0.93 | 1 ms | 2 ms | 0.47 |
| 23,040 | 12 s | 26 s | 0.97 | 1 ms | 3 ms | 0.82 |

- **一个进程按每秒 5,000 token 算。** 部署的切片在容量附近约 150 token/秒，所以够 30 个这样的副本；一块满载批处理的整卡每秒能出几千 token，那时一个进程只够一两块卡。
- **不够时：** 先让 vLLM 用 `--stream-interval 4` 把几个 token 合成一个事件（用假服务器测过：每个 token 的 CPU 减半，上限约翻倍，11,520 token/秒时首 token p99 从 4 s 降到 0.08 s，23,040 时仍跟不上；代价是文字 4 个一跳），再加路由器 Pod（第 4 节），或者换官方的。每个 token 我花约 120 µs，官方 40–50 µs。时间主要在 httpx 和它下面的纯 Python HTTP 解析器里，不在路由策略里。
- **测量时发现的问题：** 每个请求开始和结束时，httpx 的连接池会对每个空闲连接做一次系统调用。我原来最多留 256 个，每秒 120 个请求时这占了 40% 的时间，首 token p99 是 3–5 秒；改成 32 个后不到 0.1 秒（笔记本，各两次）。

数据：[router_cost](../artifacts/router/router_cost/README.md)。

## 5. 真机：同一块 GPU 上的两个副本

`scripts/router_matrix.sh`：两个 vLLM（Qwen3-4B-AWQ，各约 28k KV tokens）共用一块 MIG slice，前面是真实的路由器。0.4 sessions/s，同一组到达，3 次重复，每种策略都重新启动引擎。

| 策略 | turn p50 | turn p95 | ≤15 s | 命中，真机 | 命中，仿真 | prefill / 调用 | decode / 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|
| round-robin | 9.0 s | 18.6 s | 86% | 67% | 67% | 0.34 s | 4.31 s |
| least-loaded | 8.6 s | 16.7 s | 91% | 73% | 71% | 0.30 s | 3.93 s |
| **prefix** | 8.0 s | 16.3 s | 91% | **76%** | 75% | 0.28 s | 3.79 s |

- **命中率和仿真一致**（相差不超过 2 个百分点）。这是多副本仿真里唯一没有被单副本回放检验过的环节，所以很重要。仿真那一列来自第 4 节的 2 副本，模型和负载不同，但命中率主要取决于路由和 trace。
- **延迟上，这里不能说 prefix 比 least-loaded 好**：p50 差 −0.6 ± 0.8 s，达标率差 0 ± 7 点，只有 prefill 的差（−0.02 ± 0.01 s）是清楚的。两个副本时，仿真预测的差距本来就最小；这台机器也没到拥塞点（没有排队）。
- round-robin 明显更差：decode 每次比 least-loaded 多 0.38 ± 0.08 s，因为请求分布不均，而且被重复的 prefill 打断。
- 完整的表：[two_real_replicas.md](../artifacts/router/two_real_replicas.md)。
- 两个引擎抢同一块 GPU，所以这里**没有**测到“加副本能加吞吐”。8 副本 +20 点的结论仍然只来自仿真。

## 6. Kubernetes（kind，模拟引擎）

`RATE=2 DURATION=130 KILL_AT=85 bash scripts/k8s_vllm_test.sh OUT`：开环负载，中途强制删除一个 vLLM Pod。

| 时间 | 事件 |
|---|---|
| 0 s | 1 个副本 |
| 25 s | KEDA 把目标改为 2 |
| 46 s | 2 个副本就绪（含模拟的 20 s 加载） |
| 87 s | 强制删除一个 Pod，它正在流式输出 5 个请求 |
| 160 s | 负载结束后缩回 1 |

266 个请求，261 个成功，失败的正是那 5 个：客户端已经收到一半答案，不能换个副本重来。更早一次同样的测试里，被删的 Pod 上只有 1 个请求，而且还没输出，路由器把它转走了，0 失败。应用里的 agent 用非流式调用，第一个字节就是整个答案，所以它的请求在这种情况下都能重试。
延迟数字没有意义（笔记本 CPU 上的模拟引擎），所以不列。原始记录在 `artifacts/router/k8s_kind_simulated/`。

**监控中断时会不会缩容？** `METRIC_OUTAGE=1` 在 3 个副本运行时停掉 Prometheus：

| KEDA fallback | 结果 |
|---|---|
| 默认（`static`，2 个副本） | 20 秒内从 3 缩到 2（测试用的缩容窗口是 20 秒，正式配置是 10 分钟） |
| `currentReplicasIfHigher` | 90 秒内一直是 3 |

**引擎卡死但 `/health` 仍是 200：** `scripts/k8s_hang_test.sh OUT`，2 个副本，每秒 1 个请求，第 22 秒让一个模拟引擎卡死。

| 卡死后 | 事件 |
|---|---|
| 23 s | 路由器摘除它，7 个还没收到首字节的请求转到另一个副本 |
| 约 30 s | `VLLMStalled` 告警（同一集群的第一次测试里看到；这一次告警还在上一轮的 10 分钟窗口里） |
| 约 150 s | liveness 脚本连续 3 次失败，kubelet 重启容器 |
| 170 s | 新引擎就绪，路由器重新使用它 |

261 个请求失败 1 个：它在卡死时已经在生成，客户端 30 秒后放弃。原始记录在 `artifacts/router/k8s_hang_simulated/`。
这个测试改掉了一个设计错误：原来冷却 100 秒后只看 `/health` 就放回，而引擎还卡着，又害 8 个请求多等了 20 秒。现在因卡死而摘除的副本要**真的答出一个 token** 才能回来，冷却也从 100 秒缩短到 10 秒。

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
| preStop sleep 60 s，加 `--shutdown-timeout 80` | DNS 结果最多缓存 30 s，这期间还会有新请求；没有第二个参数，vLLM 收到 SIGTERM 会立刻中止所有请求 |
| readinessProbe 用 `/ready`，不用 `/health` | 所有检查都失败时路由器仍在尝试；如果这时 Pod 变成 unready，请求就到不了它（监控用的 Service 设了 `publishNotReadyAddresses`，不受影响） |
| vLLM 的 livenessProbe 用脚本 [liveness.py](../infra/k8s-vllm/engine/liveness.py)，不用 `/health` | 引擎进程卡死时 `/health` 仍是 200，路由器只能摘除它，没有人重启它。脚本看 token 计数器；60 秒不动就真的要 1 个 token，答不出才算失败。空闲的引擎答得出，繁忙的引擎计数器在动，所以都不会误杀。从卡死到重启约 2.5 分钟：误杀一次要重新加载模型几分钟，所以宁可慢一点 |
| 路由器的 livenessProbe 用 HTTP `/live`，不用 TCP | event loop 卡住时，内核仍会接受 TCP 连接 |
| 扩容查询加上被拒绝的请求 | 所有副本快速失败时在途数是 0，看起来像没有负载 |
| KEDA fallback 用 `currentReplicasIfHigher` | 默认行为是把副本数**设为** 2：指标丢失时，4 个忙碌的副本会被缩掉一半 |
| startupProbe 最长 20 分钟 | 模型加载要几分钟，livenessProbe 不能在此期间重启它 |
| scale-down 窗口 10 分钟 | 新副本要重新加载模型，而且 cache 是空的 |

## 7. 灰度发布和自动回滚

Status: Implemented（只用模拟引擎测过：本机演练，以及 CI 里在 kind 部署 K8s overlay；没有用真实镜像发布过）

```text
agent turn -> hash(第一条用户消息) -> 95% 旧版本
                                  -> 5%  新版本 --失败或变慢--> 路由器停掉它，全部回旧版本
```

**初学者解释**：新厨师先只做 5% 的单。退菜明显比老厨师多，或者上菜慢一倍，就先让他停下来，不等顾客都遇到。

| 决定 | 原因 |
|---|---|
| 按第一条用户消息的 hash 分流，不按请求随机分 | 一个 agent turn 的几次调用要去同一个版本，否则 prefix cache 用不上，两次调用的行为也可能不一致 |
| 和**同一时间的旧版本**比，不和固定门槛比 | 负载高或客户端发错请求时两边都会变差，不该怪新版本。“同一时间”第一版做错了，见下 |
| 流里面的错误事件也算失败 | vLLM 在流开始之后出错时，状态码早已是 200，只能在流里发 `data: {"error": ...}`。`ngram_gpu` 的 7% 失败就是这一种，第一版的 canary 完全看不见 |
| “没有被停”不等于“通过” | 新版本起不来时，流量全部退回旧版本，看起来一切正常。`router_canary_passed` 要 300 次尝试之后才变 1；`router_canary_missed_total` 和告警 `CanaryNotServing` 说明它根本没被测到 |
| 新版本出错，重试去旧版本；旧版本出错，**不**去新版本 | 新版本不能因为旧版本有麻烦就拿到超过 5% 的流量 |
| 4xx 也算失败 | 升级时常见的错误是新版本不认识某个旧参数。客户端自己的错误两边都有；同一个对话反复发同一个坏请求只算一次失败（评审发现：同一客户端重试 3–5 次就能误停一个好版本，因为它每次都被分到新版本） |
| 客户端等不及走了，也算“慢” | 新版本慢到超过客户端的 30 秒超时，就没有任何请求“完成”，第一版对此一无所知。只有等待超过旧版本中位数 2 倍才算，因为人也会随手关掉网页 |
| 用二项检验，不用“高 5 个百分点” | 见下 |

**第一版规则是错的，算过误报率才知道。** “最近 50 次里至少 3 次失败，而且比旧版本高 5 个百分点”听起来合理。但每次请求后都检查一次，偶然性就有很多次机会：两个**一样好**的版本，失败率 3% 时有 96% 会被误停。现在的规则问的是：如果新版本和旧版本一样好，出现这么多失败的概率是多少？低于 0.03% 才停。

| 旧版本失败率 | 新版本失败率 | 新版本慢几倍 | 500 次内被停 | 中位数：第几次 |
|---:|---:|---:|---:|---:|
| 1% | 1% | 1 | 0% | – |
| 3% | 3% | 1 | 2% | 325 |
| 1% | 5% | 1 | 91% | 146 |
| 1% | 10% | 1 | 100% | 47 |
| 3% | 10% | 1 | 100% | 96 |
| 1% | 30% | 1 | 100% | 10 |
| 1% | 1% | 2 | 100% | 21 |

**第二个错误：两个窗口长度不同。** 新版本看最近 100 次，旧版本看最近 500 次。流量占 5% 时，新版本的 100 次相当于旧版本的 1,900 次，所以负载高峰过去后，旧版本已经忘了高峰，新版本还记得，于是一样好的版本被停掉。评审读代码时发现了它；我原来的误报率表只测了平稳的流量，所以没看见。现在旧版本保留从“新版本最早一次还算数的尝试”开始的全部记录。

开头有一段高峰（两个版本都慢 4 倍、失败多 10 个百分点），之后恢复正常，两个版本**一样好**，300 次发布：

| 高峰的长度（请求数） | 误停：原来的窗口 | 误停：同一段时间 |
|---:|---:|---:|
| 500 | 44% | 0% |
| 1,000 | 100% | 0% |
| 1,500 | 100% | 0% |
| 4,000 | 100% | 0% |

真的有 10% 失败的版本，在 1,500 个请求的高峰之后仍然 100% 被停。

端到端演练（真实路由器和 HTTP，**模拟引擎**，10% 流量，每秒 5 个请求）：

| 新版本 | 结论 | 客户端看到的失败 |
|---|---|---:|
| 和旧版本一样 | 保留 | 0 / 275 |
| 30% 的请求返回 500 | 5 秒后停止（另一次是 13 秒） | 3 / 291 |
| 30% 的流以错误事件结束，状态码 200 | 25 秒后停止（另一次是 3 秒） | 3 / 285 |
| 慢 3 倍 | 48 秒后停止 | 0 / 276 |
| 慢到客户端 30 秒后放弃 | **89 秒后才停止** | 24 / 276 |
| 卡死，`/health` 仍是 200 | 22 秒后停止 | 0 / 285 |
| 一样好，但一个客户端把坏请求重试了 116 次 | 保留 | 0 / 276 |

“慢到放弃”是最难的一种：它还在出 token，所以不算卡死；要等客户端放弃，才知道它慢。这段时间里分给它的请求全部失败，这就是 canary 只给小比例流量的原因。

原始记录：[canary_drill_simulated.md](../artifacts/router/canary_drill_simulated.md)。

**在 kind 里走完整的发布**（`scripts/k8s_canary_test.sh`，模拟引擎，为了省时间给新版本 50% 流量，每秒 4 个流式请求）：

| 新版本 | 结论 | 失败的请求 |
|---|---|---:|
| 一样好 | 通过（300 次尝试之后） | 0 / 698 |
| 30% 的请求返回 500 | 停止 | 3 / 187 |
| 30% 的流以错误事件结束 | 停止 | 2 / 187 |
| 每 20 秒崩溃一次 | 停止 | 4 / 243 |
| 永远不就绪 | 没有通过，102 个请求由旧版本回答，告警 `CanaryNotServing` | 0 / 187 |

真的部署一次又发现两个问题：（1）首字节 10 ms 对 4 ms 也是“慢 2 倍”，好版本被停了，现在还要求至少慢 0.2 秒；（2）前两次测试里的“坏版本”其实是好版本：旧 Pod 删除后 DNS 最多缓存 30 秒，而且 `kubectl set env` 同一个名字给两次时用第一个值。第一次还有几项显示通过，因为问题（1）恰好也触发了回滚；修好（1）之后断言失败，才暴露出来。教训：断言要检查**停止的原因**，不只是“停了”。原始记录：[run.txt](../artifacts/router/k8s_canary_simulated/run.txt)。

第二次评审又用脚本复现了两个漏洞，都已修好并有测试：（1）新版本中断一阵再回来时，旧版本在那段空档里的记录没有对应物，高峰后回来的好版本 40 次里有 39 次被停；现在新版本不在时不记录旧版本。（2）客户端一看到流里的错误就断开，路由器把它记成“取消”，不算失败；现在在转发错误**之前**就记下。流到一半卡死、客户端等了 20 秒以上才走的，也算失败。

局限：

- **“通过”只排除大问题。** 仿真里，失败率从 3% 变成 10% 的版本仍有 6% 能通过，从 1% 变成 5% 的有 23%，从 1% 变成 3% 的约 80%。
- **开头完全相同的失败只算一次。** 一个客户端反复重试同一个坏请求时不该误停好版本，代价是：如果所有请求的开头都一样（固定的第一条 user 消息），1,000 次失败也只算 1 次，它不会被停。它也不会被标成“通过”，而 `router_requests_total` 的状态码仍能看到。
- **看不见“很快但错”的答案。** 0.35.0 换了 26% 的工具选择，这里不会报警。那要靠发布前的 `upgrade_gate`。
- 每天只有几十个请求时，5% 的流量要几天才能攒够样本。小流量应该调高比例。
- 决定只在内存里：路由器重启后会再试一次。告警 `CanaryRolledBack` 提醒人把新版本的副本数改成 0。
- 慢的判断不考虑负载：新版本只有一个副本，比例给太大时会因为排队而变慢。

## 8. 过载保护

Status: 路由器和应用 Implemented（有测试）；效果先仿真，再在单副本真机上证实；多副本只有**仿真**。

持续过载时，vLLM 不会拒绝任何请求，队伍一直变长，结果是**所有人**都超时。真机五分钟回放里，0.3 新会话/秒时，部署的配置只有 25–28% 的 turn 达标。

```text
应用：一个 turn 的第一次调用带上 X-Sheddable: 1
路由器：每个健康副本都已有 10 个在途请求？ -> 429，应用马上用规则引擎回答
        没有这个标记的请求（turn 的后续调用、其他客户端）-> 永远不拒绝
```

**初学者解释**：餐厅坐满了，门口就告诉新客人“今天请去隔壁”，而不是让他们进来等两小时。已经点了菜的客人，菜一定会上完。

| 决定 | 原因 |
|---|---|
| 只拒绝**新 turn**，不拒绝后续调用 | 做到一半再拒绝，前面的 GPU 时间全浪费了 |
| 由客户端标记，而不是路由器猜 | 我原来想看最后一条消息是不是 `user`，但录制的 142 次后续调用里有 15 次（自动纠错）也是。没有标记就不拒绝，默认是安全的 |
| 429，不是 503 | 应用对 5xx 会重试，还会触发熔断；429 说明服务器是好的，只是现在不接新活 |
| 上限 10，扩容目标 6 | 先扩容，新副本加载的几分钟里才拒绝 |
| 被拒绝的数量也进扩容指标 | 有了上限，在途请求数不再增长，真实需求会被藏起来 |

仿真，引擎参数按部署的配置拟合（n-gram、`--max-num-seqs 32`），每副本 0.2 / 0.3 / 0.45 新会话/秒，600 秒，5 组到达。“达标”= 模型在 15 秒内回答，分母是**所有** turn，被拒绝的算不达标：

| 副本 | 负载 | 达标：不限 → 限 10 | 拒绝 | 接受的 turn p95：不限 → 限 10 |
|---:|---:|---:|---:|---:|
| 1 | 0.2 | 78% → 90% | 4% | 25 → 16 s |
| 1 | 0.3 | 26% → **75%** | 15% | 92 → 19 s |
| 1 | 0.45 | 2% → **53%** | 36% | 296 → 21 s |
| 4 | 0.2 | 95% → 95% | 0% | 15 → 15 s |
| 4 | 0.3 | 71% → 80% | 6% | 33 → 20 s |
| 4 | 0.45 | 0% → **51%** | 34% | 299 → 22 s |

单副本不限时，不同到达序列之间差别很大（0.2 和 0.3 两行的区间都是 ±41 点），看方向，不要引用准确的差。完整表格：[shedding_simulated.md](../artifacts/router/shedding_simulated.md)。

**真机上，限流后的达标率和预测一致。** 预测写在前，真机在后：H200 16 GB 切片，单副本，部署的引擎参数，每档 300 秒，3 组到达两边相同，客户端 30 秒没有新输出就放弃：

| 负载 | 达标：不限 → 限 10 | 配对差 | 仿真预测 | 拒绝 | 答完的 turn p95 | 超时失败的 turn |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 25% → **72%** | **+47 ± 9 点** | 26 → 75% | 21% | 49 → 17 s | 0 → 0 |
| 0.45 | 5% → **56%** | **+51 ± 10 点** | 2 → 53% | 34% | 72 → 18 s | 126 → 0 |

- **为什么有用**：不限时 KV 用满，每次回放平均抢占 14 次（0.3/s），prompt 从缓存读到的比例从 76% 掉到 66%（0.45/s 时 62%），在途请求又多，每次调用的 decode 从 3.6 变成 8.3 秒。限流后 KV 最多用到 75%，没有抢占。它让 GPU 少做重复的活，所以每分钟**达标**的 turn 从 14 变成 43（0.3/s）。
- 被拒绝的学生得到的是规则引擎的回答，不是错误页。规则引擎的回答质量较低，所以这是降级，不是免费的。
- **仿真哪里不准**：不限流时，它的延迟是真机的 2–4 倍（0.3/s 的 p95：92 对 49 秒），因为仿真跑得更久、客户端不会放弃。对得上的是限流后的达标率（75 对 72%，53 对 56%）。
- p95 只算答完的 turn：0.45/s 不限流时，359 个里有 126 个超时，不在那 72 秒里。
- 局限：一块卡、一份 trace，不限那组 3 次之间差别很大。原始表格：[shedding_gpu.md](../artifacts/router/shedding_gpu.md)。

**多个路由器 Pod 要分摊上限。** 每个 Pod 只数自己转发的请求，各自限 10，每个副本实际最多 20 个，保护就失效了：4 副本、0.45/s 时达标率从 51% 掉到 5%，各自限 5 又回到 51%。我先写成“手动减半”，但那样挂掉一个 Pod 后，剩下的仍只肯接一半。现在路由器每次健康检查时从 DNS 数一次就绪的同伴（`ROUTER_PEERS`），上限除以这个数；同伴消失后，它那份自动归还。

- 上限在另外 4 组到达上选的：6、8、10、12、14 里，10 在过载时接近最好，正常负载时只多拒绝几个百分点。
- 仿真的客户端会一直等，真实应用等 30 秒就走。上面的真机回放用了 30 秒。
- 它不增加吞吐，只决定让谁得到好的回答。这个目标下，被拒绝仍然算“坏”，所以长期拒绝说明该加副本（告警 `RouterShedding`）。
- 没有按用户公平分配：一个很吵的客户端可以占满名额。应用前面有每 IP 限流。

### 扩容目标该设多少

Status: 配置 Implemented，依据只有**仿真**（[autoscale_sim.py](../backend/scripts/autoscale_sim.py)）。

一个小时里，总负载从 0.2 涨到 0.8 新会话/秒再降回来，从 2 个副本开始，最多 6 个，10 组到达。HPA 的规则照 `autoscale.yaml` 重写，路由和拒绝用真实代码。每格是“整小时达标率 / 最差 10 分钟”：

| 每副本目标 | 慢慢涨，启动 180 s | 突然涨，启动 180 s | 突然涨，启动 60 s | GPU 小时（突然涨，180 s） |
|---:|---:|---:|---:|---:|
| 4 | 98 / 96% | 95 / 81% | 98 / 95% | 4.7 |
| 5 | 97 / 93% | 95 / 81% | 97 / 93% | 4.2 |
| **6** | 96 / 91% | 93 / 74% | 96 / 90% | 3.8 |
| 8（原来） | 92 / 85% | **89** / 67% | 93 / 82% | 3.1 |
| 10 | 85 / 68% | 82 / 54% | 86 / 71% | 2.5 |
| 固定 4 个副本 | 97 / 95% | 96 / 94% | – | 4.0 |

- **改成 6**：它是这几个值里最省 GPU、又在每种情形都守住 90% 的。
- **突然的高峰，目标值救不了。** 从 8 降到 4，最差 10 分钟也只从 67% 到 81%；启动时间从 180 s 降到 60 s，目标 6 就从 74% 到 90%。加快启动（权重放本地盘、预先编译）比调目标更值得做。
- **自动扩容不一定省钱。** 高峰占半小时的时候，固定 4 个副本只比目标 6 多 4% 的 GPU，最差 10 分钟却是 94%。能预知的高峰（选课开放）应该按时间表提前加副本。固定副本数的前提是事先知道峰值。
- **启动时间，真机**（vLLM 0.19.1，Qwen3-14B-AWQ，从进程启动到 `/health` 通过，不含拉镜像和下载权重）：全新的机器 151 s（1 次）；权重已在内存、没有编译缓存 95–102 s；编译缓存也在 76–77 s（各 3 次）。所以镜像和权重已在节点上时，180 s 大致合理，60 s 目前做不到。清单里的 `emptyDir` 会让每个新 Pod 重新下载权重，那要更久，没有测。
- 局限：没有仿真拿不到 GPU 的情况；`maxReplicaCount` 在清单里是 4，仿真放宽到 6，好让目标值而不是上限起作用。

完整表格：[autoscale_target_simulated.md](../artifacts/router/autoscale_target_simulated.md)。

## 9. 怎么运行

### Reproduce

The simulated headline (8 replicas, 62% → 82% of turns within 15 s) needs no GPU, no model and about ten seconds. The trace is published as lengths and shared prefixes only, without any text:

```bash
cd backend && .venv/bin/python -m scripts.router_sim ../artifacts/agent_serving/trace_shape.json --replicas 8 --rate-per-replica 0.2 --first-repeat 200 --policies prefix,least_loaded
```

它应当打印 82 ± 3 和 62 ± 5。换 `--replicas`、`--prefill-tok-s`、`--kv-tokens` 可以看结论在什么条件下变弱。

### Run it

```bash
cd backend && ROUTER_REPLICAS=http://localhost:8000,http://localhost:8100 .venv/bin/uvicorn --factory router.main:create_app --port 9000
```

```bash
cd backend && .venv/bin/python -m pytest -q tests/test_vllm_router.py tests/test_vllm_sim.py tests/test_router_sim.py tests/test_public_trace_sim.py
```

后端只需把 `VLLM_BASE_URL` 指向路由器。`ROUTER_POLICY` 是 `prefix`（默认）、`work`（prompt 长短差别大时）、`least_loaded` 或 `round_robin`。`ROUTER_CAPACITY_BLOCKS` 设为单副本 KV tokens / 142（一块 512 字符，这个负载每 token 约 3.6 字符），记得太多会去追已经被淘汰的 cache。vLLM 开了 `--api-key` 时，路由器也要设 `VLLM_API_KEY`，否则它无法向坏副本要 token，只能凭 `/health` 放回。

## Interview Notes

### Resume bullet

见 [resume_bullets.md](resume_bullets.md)。要写明 simulated。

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
   Answer: 省下的 prefill 是有限的，排队时间没有上限。仿真里倾斜 16% 就足以让最忙的副本先排队，p50 反而比 least-loaded 慢 16 秒。
5. *(L3) 路由器挂了怎么办？*
   Answer: 新 Pod 就绪前没有 LLM 服务，应用退回规则引擎的回答；新路由器的记忆是空的，开头像 least-loaded。要高可用就放两个，由应用按对话 hash 固定选其中一个，连不上时重试另一个；随便分的话，仿真里达标率从 82% 掉到 66%，比一个还差（第 4 节）。丢掉的记忆不是问题，断掉的流才是：仿真里一个 Pod 挂掉会断 31 个请求，两个时是 17 个，0.2/s 时之后一分钟的达标率没有变化，接近满载时低约 3 点。

6. *(L3) 仿真只用一个副本拟合，凭什么相信多副本的结论？*
   Answer: 单副本：参数固定后，对 9 次五分钟回放的预测，p50 误差最大 14%，p95 最大 37%（过载时偏悲观），命中率对得上。多副本之间除了路由没有别的交互，而路由用的就是真实代码。两个真机副本上的命中率也和仿真相差不到 2 个百分点。没有验证的是真实副本之间的差异，比如网络和各自的速度不同，所以我只报告策略之间的差，不报告绝对延迟。
7. *(L3) 一个引擎卡住了，`/health` 还是 200，但不出 token，怎么办？*
   Answer: 这叫 gray failure。路由器累计每个副本“有活却没有输出”的时间，满 20 秒判定卡死，把还没收到首字节的请求转走；之后每隔几秒向它要一个 token，答得出才放回。从引擎停下到转走约 23–25 秒，因为检查有间隔；应用的超时是 30 秒，所以卡死时已经等了超过约 5 秒的请求来不及救。有两个容易错的地方，我第一版都错了：（1）客户端超时比判定时间短时，每次断开都会让计时归零，卡死的副本永远不被发现，所以时间要**跨请求累计**；（2）不用流式的长回答本来就没有字节，会误杀健康的副本，所以静默 2 秒后每次检查都读引擎的 `generation_tokens_total`，它在涨就不算卡死（原来 10 秒才读一次，会把很久以前的 token 当成现在的进展，检测最多晚 10 秒）。按副本判断而不是按请求判断，因为在长队里等的请求很慢，但它的副本仍在出 token；按请求超时会在过载时引发重试风暴。已经输出一半的流不会转走。
8. *(L3) 为什么扩容目标是每副本 6 个在途请求？*
   Answer: 先估算范围。用 Little's law，每秒调用数 × 每次调用的时间，数字来自部署配置的五分钟真机回放：0.2 sessions/s 时 1.17 × 3.2 ≈ 4 个在途，达标率 99%；0.25 时 1.46 × 5.0 ≈ 7 个，77%。后来补测的 0.225 是约 5 个在途，89%。所以合理的值在 4 和 7 之间，而我原来设的是 8。然后仿真一个小时的涨落，连同新副本的启动时间：8 在突然的高峰里只有 89% 达标，6 在四种情形里都在 90% 以上，多用约 20% 的 GPU。要是负载长时间恰好停在每副本 6 个，真机数据说达标率会略低于 90%；HPA 向上取整，所以平均在途通常低于目标。显存不是限制：每次调用自己占约 1.6k tokens，32.4k 的 cache 放得下约 18 个。
   英文说法: "I sized it from the latency objective, not from memory. Little's law gave me the range, and a simulated hour with replica start-up time showed that 8 misses the objective in a sudden peak while 6 holds it, for about 20% more GPU time."

9. *(L3) How does your canary decide, and how often is it wrong?*
   Answer: "After every attempt it asks how likely that many failures would be if the new version were as good as the old one, using the old version's failure rate from the same period. Below 0.03% it stops. My first rule was a fixed margin of five points. I simulated equally good versions and it stopped 96% of them at a 3% failure rate, because checking after every request gives chance many tries. The binomial rule stops 2% of those and still catches a version with 10% failures after about 47 attempts when the old one fails 1%, or 96 when it fails 3%. A review then found a second mistake: the two windows covered different time spans, so after a load peak the new version still remembered it and the old one didn't. Every equally good version was stopped. My false-positive table had only tested steady traffic."

10. *(L3) Under overload, why not just let requests queue?*
   Answer: "Arrivals don't slow down, so the queue has no limit and every turn misses its deadline; the GPU stays busy producing answers nobody waits for. I refuse new turns at ten requests per replica and let the app answer from its rules engine. On one GPU at 0.3 sessions per second, that raised the turns answered by the model within 15 seconds from 25 to 72 percent; 21 percent were refused. With four replicas I only simulated it. The details matter: refuse at the start of a turn, not in the middle; use 429 so the client's circuit breaker doesn't open; and count refusals as demand, or the limit hides the load from the autoscaler."

11. *(L3) You balance by the number of requests. What if one replica holds three huge prompts?*
   Answer: "Then the count is wrong, and I would see it as queueing on one replica while others are idle. For this traffic it is good enough: prompts are 3.1k tokens at the median and 4.5k at the 95th percentile, and every request shares the first 1.8k. For mixed traffic it is wrong, and I measured how much: on two public traces with prompts up to 126k tokens, a policy that counts uncached tokens carries 12 and 5 percent more load, and cuts the p99 of the first token from 7.4 seconds to 4.5 and 3.7. Those engines are simulated, and with prefill twice as fast the extra capacity is within the noise. Past capacity it is worse than counting requests, so it needs the overload limit. My first version forgot the cost of decoding. It won on the public traces and dropped my own traffic from 96 percent in time to zero, so now I test a policy on more than one kind of traffic before I believe it."
12. *(L3) At a 5% share a canary needs 47 attempts to catch 10% failures. What with little traffic?*
   Answer: "That is about 940 requests in total. With a few hundred requests a day I would raise the share, or not rely on live traffic at all: replay recorded calls against the new version first, which is what the upgrade gate does. The canary is for what a replay can't show, such as real load."
13. *(L3) A new version is fast but wrong, and it already has all the traffic. What do you do?*
   Answer: "Roll back first with `kubectl rollout undo`; loading the old model takes minutes, so I keep its replicas until the new version has run for a while. The signal would be the share of answers that fail the grounding check, which is a label on the agent-turn metric. Then I add the failing requests to the labelled set, because the upgrade gate missed them."
14. *(L3) Loading a replica takes minutes. Isn't scaling on requests in flight too late?*
   Answer: "For a sudden peak, yes. In simulation a sudden fourfold peak with three minutes of start-up leaves 74% of turns in time in the worst ten minutes, even at my target of 6. Refusing new turns covers those minutes. Course registration is on a calendar, so a scheduled minimum would do more than a predictive model."

15. *(L3) How do you run two routers without a shared store?*
   Answer: "The client picks the router with rendezvous hashing on the conversation, so each router keeps a complete memory of its own conversations. I considered Redis, but that puts a network call and a new failure in front of every request to protect a memory that is cheap to lose. What did break was the overload limit: each router counts only its own requests, so two routers with a limit of ten allow twenty per replica. In simulation that took the share of good turns from 51 to 5 percent. Halving the setting by hand fixes it until one router dies, so now each router counts its live peers and divides the limit."

16. *(L3) Why write a router when the vLLM project has one?*
   Answer: "To learn, and I would run theirs in production. I put both in front of the same simulated engines with the same traffic. Its defaults did badly, 46% of turns in time against 95%, because it balances only when two replicas are more than 64 requests apart and all my requests share a system prompt, so they pile up on one. With the threshold lowered it was two points behind mine at the lower load and seven at the higher, and I tuned mine on this traffic, so I don't claim a better algorithm. I also ran my own router twice as a control, and the two runs differed by at most one point. What theirs did not see was an engine that hangs while /health says 200, or one that answers 200 and then streams an error, so I would pair it with a probe that generates a token."

17. *(L3) Tell me about a fix of yours that made things worse.*
   Answer: "I made a replica that had failed answer a test request before it got users again. All tests passed. Then a review tried it with a single replica under overload: with no healthy replica the router still sends requests, but my overload limit counted only healthy replicas, so it was off. The queue grew to 142, the replica was too busy to answer the test in two seconds, and an eight-second fault lasted until the load ended. That is a metastable failure: the recovery needs less load, and the failure itself keeps the load up. Now the limit also holds when nothing is healthy, and a complete answer to a user counts as the proof. The same scenario recovers in 14 seconds. I now test a protection together with overload and with the smallest number of replicas."

18. *(L3) What does your router cost, and when does it become the bottleneck?*
   Answer: "Two to four milliseconds on the first token, up to about 5,000 tokens per second for one process. Tokens, not requests, because vLLM sends one event per token and the router forwards each. My replicas make about 150 tokens per second, so that is thirty of them, but only one or two fully loaded big GPUs. The official router in Rust needs about a third of the CPU per token and uses several cores. Before adding pods I would raise vLLM's stream interval so that one event carries several tokens; with four, one process handled about twice as much in my test, not four times, because each request has a fixed cost too. Measuring this also found a real bug: my connection pool kept up to 256 idle connections and the HTTP library checked every one with a system call per request, which put seconds on the p99."

19. *(L3) You try a 500 again on another replica. What if the request itself is what breaks the engine?*
   Answer: "Then the retry spreads the damage, and it did: a reviewer showed that one such request, which the client itself sends three times, took both of two healthy replicas out of traffic. Now the router remembers where a request failed first. If the same request also fails on a second replica, the request is the suspect, so that failure and its later ones count against nobody, and the client gets the engine's own error instead of my 503. Two replicas that are really broken are still taken out, because each is the first one for some requests. In the reviewer's test, with a bad request every five seconds, both replicas now stay up for all 120 seconds; before, 30 and 74."

20. *(L3) Your overload limit counts requests per replica. What if one of two replicas is dead?*
   Answer: "That was a second bug from the same review ([data](../artifacts/router/double_faults_simulated/README.md)). When no replica was healthy I refused only if all of them were at the limit, but a dead one stays at zero for ever, so nothing was refused. A burst of errors of eight seconds on the good replica then became an outage of about a minute, with 70 requests in flight instead of ten. Now, when none is healthy, one full replica is enough to refuse. The same test then peaks at 11 and serves again right after the burst. Trying more pairs I found a third one: during a canary rollout the limit counted only the old version, so the new one got 47 requests and was rolled back for being slow. The lesson: test a protection against two faults at once, with the smallest number of replicas."

### Failure modes

- **失败得快的副本会吸走所有请求。** 副本返回 200 后立刻发错误事件时，它的在途数总是接近 0，两种策略都会选它：评审的复现里 200 个请求全部失败，而它一直被当成健康的，因为只有 canary 会看流里的错误。现在流里的错误和 5xx 一样计数，连续 3 次就摘掉 10 秒；错误码是 4xx 时不算，那是客户端的问题。

- **一个通过了全部测试的修复，造成了更大的故障。** 我让坏副本先答出一个 token 再回来，本意是保护用户。评审用单个副本、过载的流量和 8 秒的 500 错误试了一次：副本被摘掉后，路由器“没有别的可用，只好照样发给它”，而过载上限只数健康的副本，所以不再生效；队列涨到 142 个，副本忙得 2 秒内答不出测试 token，一直回不来，之后的 313 个 turn 里 262 个失败，按时完成的是 0。故障只有 8 秒，影响却一直持续到负载结束，这叫 **metastable failure**。改了两处：没有健康副本时上限照样生效；用户的请求在摘除期间得到完整回答，也算“答出来了”。同样的场景重跑：14 秒后放回，在途不超过 10，0 失败（模拟引擎，各一次）。
- **读得慢的客户端会让空闲的副本被当成卡死。** 引擎早已生成完，只是客户端还没读，路由器却在计“有活没输出”的时间。现在只数路由器在等引擎的时间，不数在等客户端的时间。

- 审查发现第一版在收到 header 后就认为成功，副本在 prefill 中途崩溃时请求会丢；现在等第一个字节。
- 客户端在第一个 chunk 之前断开时，generator 从未启动，它的 `finally` 不会执行，在途计数永远多 1。释放现在放在 response 对象里。

### Student TODO

用 `python -m scripts.router_sim <trace> --policies prefix:1.0,prefix:1.05,prefix:2` 预测再验证：上限为 1.0 时命中率会降多少，为什么不会降到 round-robin 的水平？
