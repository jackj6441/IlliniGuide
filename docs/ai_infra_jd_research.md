# AI Infra 岗位技能调研（55 份 JD）

结论：在这 55 份 JD 里，写进要求最多的是 Python（32）、distributed systems（26）、C/C++（26）、inference/serving 经验（23）和 profiling（23）。Kubernetes（18）集中在集群岗，CUDA（要求 12，加分 12）集中在性能岗。开源贡献从未列为硬性要求，但有 26 份列为加分项，是单项最高的加分技能。

本文只总结市场要求，不评价本项目。

## 1. 方法、日期与局限

- **查看日期**：2026-12-22。所有 JD 当天都能从公开来源读到。
- **数量**：55 份 JD，28 家公司，其中 14 份为实习、co-op、应届或明确欢迎应届（表中标 `*`）。
- **来源**：Greenhouse、Ashby、Lever 的公开职位接口，NVIDIA 的 Workday 招聘站，amazon.jobs，Google Careers。没有使用需要登录的网站，也没有绕过验证码。搜索结果只用来找线索，不计入统计。
- **挑选方式**：先按标题关键词筛选，再人工挑选，使五类岗位和不同类型的公司都有覆盖。
- **编码方式**：人工阅读要求部分并逐份编码，再用关键词脚本核对漏项。每份 JD 对每个技能最多计一次，要求（R）优先于加分（P）。
  - R：Minimum / Required / What we need to see，以及「You may be a good fit if」这类主列表。后者语气较软，所以 R 不全是硬门槛。
  - P：Preferred / Nice to have / Bonus。
  - 「Python 或 C++」「vLLM、SGLang 等」这类任选清单中的每一项都计入 R，因此会高估单项技能的硬性程度。
  - 只在职责描述里出现的技能不计入。

局限：

1. 这是小规模、非随机样本，只能看大致次序，不能推断整个市场的比例。相差两三份没有意义。
2. NVIDIA 6 份、SambaNova 4 份、Amazon 4 份，样本偏向这几家。SambaNova 占了 14 份初级岗位中的 4 份。
3. 发布日期取自招聘系统，可能是首次发布日。Baseten 有两份首次发布于 2025 年 7 月和 8 月，查看当天仍在招聘，因此保留。三份 Google JD 没有取到发布日期。
4. 编码由 AI（Claude）阅读完成，没有人工复核。软性表述（如「performance」「reliability」）的归类带有主观判断。
5. Meta、Microsoft、AMD、Apple 没有纳入：Apple 的 JD 页面没有解析出要求正文，Meta 的页面没有进一步解析，AMD 的页面请求失败，Microsoft 没有尝试。

## 2. JD 列表

「日期」是招聘系统给出的发布日期；所有链接的查看日期都是 2026-12-22。

| # | 公司 | 职位 | 级别 / 年限 | 类别 | 日期 | 链接 |
|---|---|---|---|---|---|---|
| 1 | Etched | Inference Intern | Intern* | 推理 | 2025-12-08 | [JD](https://jobs.ashbyhq.com/Etched/6f23713f-5409-45b7-aae8-adb8710cdbc3) |
| 2 | Inferact | Inference Engineering, Co-op | Co-op* | 推理 | 2026-11-19 | [JD](https://jobs.ashbyhq.com/inferact/2b6032f9-12a5-4083-b5e6-4bec5376cbaa) |
| 3 | Inferact | Member of Technical Staff, Kernel Engineering | 未标注 | 性能/kernel | 2026-01-22 | [JD](https://jobs.ashbyhq.com/inferact/384d9db8-c712-4caa-8091-444b4189e161) |
| 4 | Inferact | Member of Technical Staff, Post-Training Infrastructure | 1 年+，欢迎应届* | 训练 | 2026-12-15 | [JD](https://jobs.ashbyhq.com/inferact/d472197c-c714-4c2e-a455-b31dee2d1db7) |
| 5 | Snowflake | Software Engineer Intern AI/ML - Warsaw (2027) | Intern* | ML 平台 | 2026-10-12 | [JD](https://jobs.ashbyhq.com/snowflake/418a8f32-1658-47d9-9450-ed3a6e947215) |
| 6 | Snowflake | Intermediate/ Senior Software Engineer - Cortex LLM Training Platform | 3 年+/6 年+ | 训练 | 2026-09-17 | [JD](https://jobs.ashbyhq.com/snowflake/55e9aa63-e7b6-43b7-9ca7-8cc398dbbb00) |
| 7 | SambaNova | AI Performance Engineer - New Grad | New grad* | 性能/kernel | 2026-10-20 | [JD](https://sambanova.ai/sambanova-available-positions/?gh_jid=6224936004) |
| 8 | SambaNova | ML Infrastructure Engineer - New Grad | New grad* | 推理 | 2026-10-27 | [JD](https://sambanova.ai/sambanova-available-positions/?gh_jid=6224938004) |
| 9 | SambaNova | Runtime Engineer - New Grad | New grad* | 性能/kernel | 2026-10-27 | [JD](https://sambanova.ai/sambanova-available-positions/?gh_jid=6224843004) |
| 10 | SambaNova | Cloud Platform Engineer - New Grad | New grad* | GPU 集群/K8s | 2026-10-27 | [JD](https://sambanova.ai/sambanova-available-positions/?gh_jid=6224940004) |
| 11 | Together AI | Senior/Junior AI Inference Reliability Engineer, Compute Infra | Senior/Junior 混合 | GPU 集群/K8s | 2026-10-27 | [JD](https://job-boards.greenhouse.io/togetherai/jobs/5268939007) |
| 12 | Anthropic | Staff + Senior Software Engineer, Inference | Staff + Senior | 推理 | 2026-08-17 | [JD](https://job-boards.greenhouse.io/anthropic/jobs/5385998008) |
| 13 | OpenAI | Software Engineer, Model Serving Platform (Performance) | 未标注 | 推理 | 2026-12-14 | [JD](https://jobs.ashbyhq.com/openai/afbb911e-31db-4cfc-959a-87bbe8912f09) |
| 14 | OpenAI | Training Performance Engineer | 未标注 | 训练 | 2025-10-16 | [JD](https://jobs.ashbyhq.com/openai/6eb386ac-9056-4795-aa79-a27e105faf5c) |
| 15 | Baseten | Software Engineer - Inference Performance | 未标注 | 推理 | 2026-10-05 | [JD](https://jobs.ashbyhq.com/baseten/7cb19a05-8e5b-44cf-b3e7-19949e2eff04) |
| 16 | Baseten | Software Engineer - GPU Kernels | 未标注 | 性能/kernel | 2025-07-17 | [JD](https://jobs.ashbyhq.com/baseten/ddb5bc98-6116-49a2-802e-1c05398663f1) |
| 17 | Baseten | Software Engineer - Training Infrastructure | 5 年+ | 训练 | 2025-08-29 | [JD](https://jobs.ashbyhq.com/baseten/6f947409-2bc0-491a-81b3-507cdc95df85) |
| 18 | Perplexity | Member of Technical Staff (AI Inference Engineer) | 3 年+ | 推理 | 2026-04-13 | [JD](https://jobs.ashbyhq.com/Perplexity/8a976851-9bef-4b07-8d36-567fa9540aef) |
| 19 | Perplexity | Member of Technical Staff (Software Engineer, GPU Cluster Infrastructure) | 未标注 | GPU 集群/K8s | 2026-10-28 | [JD](https://jobs.ashbyhq.com/Perplexity/886f4ab3-e691-45ed-b2db-069edf6f5413) |
| 20 | CoreWeave | Senior Software Engineer I, Inference | 4 年+ | 推理 | 2026-01-23 | [JD](https://coreweave.com/careers/job?4647603006&board=coreweave&gh_jid=4647603006) |
| 21 | CoreWeave | Senior Software Engineer - GPU Kernel Authoring & Optimization | 5 年+ | 性能/kernel | 2026-07-14 | [JD](https://coreweave.com/careers/job?4697100006&board=coreweave&gh_jid=4697100006) |
| 22 | CoreWeave | Software Engineer, Kubernetes Core Interfaces | 3 年+ | GPU 集群/K8s | 2026-02-20 | [JD](https://coreweave.com/careers/job?4656273006&board=coreweave&gh_jid=4656273006) |
| 23 | Databricks | Staff Software Engineer- Foundation Model Inference | 8 年+ | 推理 | 2026-07-24 | [JD](https://databricks.com/company/careers/open-positions/job?gh_jid=8649279002) |
| 24 | Adaption | Inference Engineer | 5 年+ | 推理 | 2026-12-16 | [JD](https://jobs.ashbyhq.com/adaption/8dae2814-dcde-4dd4-ae08-720825b8ae7e) |
| 25 | Anyscale | Distributed LLM Inference Engineer | 未标注 | 推理 | 2026-05-27 | [JD](https://jobs.ashbyhq.com/anyscale/1cf38233-8aa0-47f8-9d85-65ce27bc3047) |
| 26 | Nebius | Senior Machine Learning Engineer, LLM Inference Optimization | Senior | 推理 | 2026-09-23 | [JD](https://careers.nebius.com/?gh_jid=4984012101) |
| 27 | Nebius | Site Reliability Engineer - GPU Cluster Qualification & Performance | 未标注 | GPU 集群/K8s | 2026-12-18 | [JD](https://careers.nebius.com/?gh_jid=5084571101) |
| 28 | Cohere | Staff Software Engineer, Inference Infrastructure | 5 年+ | 推理 | 2026-01-12 | [JD](https://jobs.ashbyhq.com/cohere/41f23dad-9da2-451a-bd1e-a1800437cb64) |
| 29 | Cohere | Software Engineer, GPU Infrastructure | 未标注 | GPU 集群/K8s | 2026-11-06 | [JD](https://jobs.ashbyhq.com/cohere/735f26a3-9456-49e2-8f84-23804534cfe4) |
| 30 | Modal | Member of Technical Staff - Inference Runtime | 未标注 | 推理 | 2026-10-05 | [JD](https://jobs.ashbyhq.com/modal/6195f552-ca6f-4540-b7f6-e7e6054e47ad) |
| 31 | Figure AI | Staff AI Inference and Acceleration Engineer | 8 年+ | 性能/kernel | 2026-06-26 | [JD](https://job-boards.greenhouse.io/figureai/jobs/4692572006) |
| 32 | Figure AI | Helix AI Engineer, Training Performance | 3 年+ | 训练 | 2026-08-14 | [JD](https://job-boards.greenhouse.io/figureai/jobs/4705296006) |
| 33 | Graphcore | Infrastructure and MLOps Engineer | 未标注 | ML 平台 | 2026-07-16 | [JD](https://job-boards.greenhouse.io/graphcore/jobs/8636574002) |
| 34 | Graphcore | Cloud Software Engineering Intern | Intern* | GPU 集群/K8s | 2026-12-02 | [JD](https://job-boards.greenhouse.io/graphcore/jobs/8959826002) |
| 35 | Stripe | Staff Engineer, ML Platform | 10 年+ | ML 平台 | 2026-06-02 | [JD](https://stripe.com/jobs/search?gh_jid=7939868) |
| 36 | Roblox | Principal Engineer - ML Platform | 6 年+ | ML 平台 | 2026-05-05 | [JD](https://careers.roblox.com/jobs/7872401?gh_jid=7872401) |
| 37 | Waabi | Senior / Staff ML Ops Engineer | 5 年+ | ML 平台 | 2026-09-23 | [JD](https://jobs.lever.co/waabi/1c01bf84-38e3-42db-990c-29c9195443ba) |
| 38 | TensorWave | Senior Staff Infrastructure Engineer – Kubernetes Platform | 7 年+ | GPU 集群/K8s | 2026-07-08 | [JD](https://jobs.ashbyhq.com/TensorWave/4932c835-6d13-4770-b3e6-802bb48cfc57) |
| 39 | Lambda | Senior Software Engineer - Managed Kubernetes | 6 年+ | GPU 集群/K8s | 2026-09-24 | [JD](https://jobs.ashbyhq.com/Lambda/c349334c-6329-4399-a034-93a68a51c925) |
| 40 | Prime Intellect | Member of Technical Staff - GPU Infrastructure | 3 年+ | GPU 集群/K8s | 2026-07-08 | [JD](https://jobs.ashbyhq.com/PrimeIntellect/297d925e-5a42-40bd-b02f-5c928d226f18) |
| 41 | Prime Intellect | Research Engineer - Distributed Training | 未标注 | 训练 | 2026-07-08 | [JD](https://jobs.ashbyhq.com/PrimeIntellect/8bd52610-175c-42a7-a7cd-b29c45f9d305) |
| 42 | Reflection AI | Member of Technical Staff - Pre-Training Infra | 未标注 | 训练 | 2026-03-24 | [JD](https://jobs.ashbyhq.com/reflectionai/5f773a1e-fee2-427d-88f5-0eee11b76d77) |
| 43 | NVIDIA | Senior Research Engineer, Foundation Model Training Infrastructure | 10 年+ | 训练 | 2026-11-25 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/US-CA-Santa-Clara/Senior-Research-Engineer--Foundation-Model-Training-Infrastructure_JR1992361) |
| 44 | NVIDIA | Principal AI and ML Infra Software Engineer, GPU Clusters | 15 年+ | GPU 集群/K8s | 2026-11-25 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/US-CA-Santa-Clara/Principal-AI-and-ML-Infra-Software-Engineer--GPU-Clusters_JR2017185) |
| 45 | NVIDIA | Senior Software Engineer - Kubernetes AI Infrastructure | 8 年+ | GPU 集群/K8s | 2026-10-06 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/Israel-Tel-Aviv/Senior-Software-Engineer---Kubernetes-AI-Scheduler_JR2020152) |
| 46 | NVIDIA | Software Engineer, DL Kernel Libraries - New College Grad 2027 | New grad* | 性能/kernel | 2026-11-25 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/US-CA-Santa-Clara/Software-Engineer--DL-Kernel-Libraries---New-College-Grad-2027_JR2027337) |
| 47 | NVIDIA | Software Engineering Intern, AI Inference Systems - Summer 2027 | Intern* | 推理 | 2026-12-02 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/Canada-Toronto/Software-Engineering-Intern--AI-Inference-Systems---Summer-2027_JR2030447) |
| 48 | NVIDIA | Deep Learning Software Engineer, Inference and Model Optimization - New College Grad 2027 | New grad（另要 2 年相关工作或研究）* | 推理 | 2026-11-30 | [JD](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/US-CA-Santa-Clara/Deep-Learning-Software-Engineer--Inference-and-Model-Optimization---New-College-Grad-2027_JR2030928) |
| 49 | Amazon | Software Development Engineer, AI/ML, AWS Neuron, Model Inference | 3 年+ | 推理 | 2026-12-12 | [JD](https://www.amazon.jobs/en/jobs/10627458/software-development-engineer-ai-ml-aws-neuron-model-inference) |
| 50 | Amazon | Software Engineer II - AI/ML, Neuron Inference, Neuron Inference | 3 年+ | 推理 | 2026-10-30 | [JD](https://www.amazon.jobs/en/jobs/10588736/software-engineer-ii-ai-ml-neuron-inference-neuron-inference) |
| 51 | Amazon | Software Development Engineer II, AWS SageMaker AI | 3 年+ | ML 平台 | 2026-08-05 | [JD](https://www.amazon.jobs/en/jobs/10492392/software-development-engineer-ii-aws-sagemaker-ai) |
| 52 | Amazon | ML Systems Software Development Engineer Intern, Annapurna Labs - 2027 | Intern* | 性能/kernel | 2026-09-11 | [JD](https://www.amazon.jobs/en/jobs/10538066/ml-systems-software-development-engineer-intern-annapurna-labs-2027) |
| 53 | Google | Software Engineer III, XLA GPU, AI/ML | 1–2 年+ | 性能/kernel | 页面未取到 | [JD](https://www.google.com/about/careers/applications/jobs/results/73859623051764422-software-engineer-iii-xla-gpu-aiml) |
| 54 | Google | Software Engineer, ML Infrastructure, PhD, Early Career, 2027 | PhD early career* | 性能/kernel | 页面未取到 | [JD](https://www.google.com/about/careers/applications/jobs/results/139786798740972230-software-engineer-ml-infrastructure-phd-early-career-2027) |
| 55 | Google | Senior Software Engineer, AI Foundry, Core Bulk Inference | 5 年+ | 推理 | 页面未取到 | [JD](https://www.google.com/about/careers/applications/jobs/results/134407434880852678-senior-software-engineer-ai-foundry-core-bulk-inference) |

## 3. 技能频率

分母：全部 55 份；初级 14 份；其他 41 份。按「要求」数量排序。

| 技能 | 代码 | 要求 | 加分 | 合计 / 55 | 初级要求 / 14 | 初级加分 / 14 | 其他要求 / 41 |
|---|---|---:|---:|---:|---:|---:|---:|
| Python | PY | 32 | 2 | 34 | 13 | 0 | 19 |
| Distributed systems | DSYS | 26 | 2 | 28 | 6 | 1 | 20 |
| C / C++ | CPP | 26 | 1 | 27 | 9 | 0 | 17 |
| LLM / ML inference 或 serving 经验（含下一行） | INF | 23 | 10 | 33 | 7 | 3 | 16 |
| Profiling / benchmarking / performance analysis | PROF | 23 | 5 | 28 | 4 | 4 | 19 |
| PyTorch / JAX / TensorFlow 使用 | PTF | 18 | 10 | 28 | 7 | 3 | 11 |
| Go 或 Rust | GR | 18 | 6 | 24 | 6 | 3 | 12 |
| Kubernetes | K8S | 18 | 5 | 23 | 3 | 1 | 15 |
| GPU / accelerator 架构 | ARCH | 15 | 3 | 18 | 3 | 3 | 12 |
| Linux / OS internals | LNX | 15 | 1 | 16 | 5 | 1 | 10 |
| 具名 inference engine（vLLM、SGLang、TensorRT / TensorRT-LLM） | SRV | 14 | 9 | 23 | 6 | 3 | 8 |
| 沟通与跨团队协作（JD 明写） | COM | 14 | 1 | 15 | 5 | 1 | 9 |
| CUDA / GPU kernel 编程（含 Triton、CUTLASS 等） | CUDA | 12 | 12 | 24 | 3 | 4 | 9 |
| 生产运维 / reliability / on-call | REL | 11 | 2 | 13 | 0 | 1 | 11 |
| Distributed training / parallelism（FSDP、Megatron、tensor parallel） | DTR | 10 | 7 | 17 | 1 | 1 | 9 |
| 高速互联（InfiniBand、RDMA、NVLink） | NET | 9 | 8 | 17 | 2 | 0 | 7 |
| Container / Docker / container runtime | CTR | 9 | 1 | 10 | 3 | 0 | 6 |
| Ray / Slurm | RS | 8 | 9 | 17 | 1 | 2 | 7 |
| NCCL / collective communication | COL | 8 | 9 | 17 | 2 | 1 | 6 |
| 公有云或 cloud infrastructure | CLD | 8 | 7 | 15 | 1 | 2 | 7 |
| 通用 networking（TCP/IP、CNI、网络排障） | GN | 8 | 2 | 10 | 2 | 2 | 6 |
| Quantization / mixed precision | QNT | 7 | 3 | 10 | 0 | 1 | 7 |
| KV cache、batching、prefill/decode | KVB | 7 | 1 | 8 | 1 | 0 | 6 |
| 算法、数据结构等 CS 基础 | CS | 7 | 1 | 8 | 6 | 0 | 1 |
| ML compiler / framework internals（torch.compile、MLIR、XLA） | COMP | 6 | 12 | 18 | 3 | 5 | 3 |
| Observability（metrics、logs、tracing） | OBS | 6 | 4 | 10 | 1 | 1 | 5 |
| MLOps 工具与平台（registry、Airflow、Kubeflow） | MLO | 5 | 3 | 8 | 0 | 0 | 5 |
| API / backend service / SDK 设计 | API | 5 | 2 | 7 | 0 | 1 | 5 |
| Transformer / LLM 架构知识 | LLM | 4 | 5 | 9 | 1 | 2 | 3 |
| CI/CD | CI | 4 | 2 | 6 | 1 | 2 | 3 |
| Terraform / IaC（含 Ansible） | IAC | 3 | 5 | 8 | 1 | 2 | 2 |
| Speculative decoding | SPEC | 3 | 2 | 5 | 1 | 0 | 2 |
| 开源贡献 | OSS | 0 | 26 | 26 | 0 | 10 | 0 |

### 逐份编码

编号对应第 2 节，代码对应上表。用这张表可以重新计算所有数字。

| # | 公司 | 要求（R） | 加分（P） |
|---|---|---|---|
| 1* | Etched | PY CPP DSYS LNX ARCH COMP NET SRV INF LLM | GR PTF GN |
| 2* | Inferact | PY CPP GR CS COM | DSYS CUDA COMP LNX GN K8S CLD PTF SRV INF IAC RS PROF OSS |
| 3 | Inferact | CUDA ARCH CPP PY PROF | QNT COMP SRV INF OSS |
| 4* | Inferact | DTR SRV INF | OSS CUDA COL REL LLM |
| 5* | Snowflake | PY GR PTF DSYS INF COM | — |
| 6 | Snowflake | DSYS K8S PTF DTR RS CUDA COL SRV INF REL | — |
| 7* | SambaNova | PY CPP CS PTF SRV INF CUDA | QNT COMP DTR ARCH OSS PROF |
| 8* | SambaNova | PY CS DSYS SRV INF SPEC KVB PTF | OSS API |
| 9* | SambaNova | CPP GR PY NET COL LNX | PROF OSS |
| 10* | SambaNova | PY GR LNX DSYS GN CTR K8S CLD IAC OBS CI | SRV INF OSS |
| 11 | Together AI | DSYS NET K8S OBS REL INF | — |
| 12 | Anthropic | DSYS | INF KVB K8S CLD PY GR |
| 13 | OpenAI | DSYS GR PROF GN LNX OBS REL | API INF |
| 14 | OpenAI | PY CPP DTR PTF DSYS PROF | GR CUDA COL COMP |
| 15 | Baseten | PY CPP QNT SPEC KVB PTF SRV INF LLM ARCH | CUDA OSS DSYS PROF CLD |
| 16 | Baseten | ARCH CPP PROF CUDA QNT | LLM OSS |
| 17 | Baseten | GR K8S DSYS OBS MLO PROF | PY CLD COL PTF DTR |
| 18 | Perplexity | CUDA LLM DSYS REL GR PY PTF ARCH INF QNT SPEC KVB PROF | COMP COL NET DTR K8S |
| 19 | Perplexity | K8S NET CLD DSYS GR CPP INF | CUDA SRV RS OBS |
| 20 | CoreWeave | PY PROF SRV INF KVB QNT COM | SPEC |
| 21 | CoreWeave | CUDA ARCH PROF CPP PY SRV INF COM NET | COL K8S RS OSS PTF COMP |
| 22 | CoreWeave | GR K8S LNX GN | — |
| 23 | Databricks | DSYS API INF CI OBS CLD | SRV RS PTF OSS MLO |
| 24 | Adaption | INF KVB SRV PY CPP GR CUDA COL QNT PROF | — |
| 25 | Anyscale | INF PTF DSYS | RS SRV OSS COMP CUDA |
| 26 | Nebius | PY PTF INF SRV RS KVB DTR LLM COM DSYS PROF | QNT SPEC CUDA OSS COL NET |
| 27 | Nebius | LNX DSYS PROF COL PY GR CPP COM NET | IAC |
| 28 | Cohere | DSYS K8S CLD LNX GR CPP INF ARCH REL | — |
| 29 | Cohere | K8S LNX GN PY GR PROF | NET COL |
| 30 | Modal | LNX CTR GR PROF | CUDA NET INF OSS |
| 31 | Figure AI | INF SRV COMP QNT ARCH PROF CPP PY COM CUDA PTF | — |
| 32 | Figure AI | ARCH PROF COL NET PY CUDA CPP COMP | OSS SRV INF PTF DTR |
| 33 | Graphcore | PY CLD LNX CI K8S | MLO IAC OBS GR CPP |
| 34* | Graphcore | PY CPP GR CTR K8S LNX COM GN | CI |
| 35 | Stripe | DSYS API MLO INF COM REL | DTR OSS |
| 36 | Roblox | MLO API K8S RS INF COL DTR QNT KVB COM REL | — |
| 37 | Waabi | PY API CLD IAC DTR PTF MLO CTR CI COM REL | COL NET RS OSS |
| 38 | TensorWave | K8S LNX CTR GN DSYS REL | NET OBS |
| 39 | Lambda | K8S DSYS OBS GR PY LNX GN CTR CLD REL | RS COL NET OSS |
| 40 | Prime Intellect | RS K8S NET ARCH IAC PY CTR LNX PROF | DTR PTF OSS |
| 41 | Prime Intellect | PTF DTR SRV INF RS PROF ARCH | CUDA COMP NET OSS |
| 42 | Reflection AI | DTR COL PROF | — |
| 43 | NVIDIA | MLO DTR PTF CUDA K8S PY CPP RS | OSS LLM |
| 44 | NVIDIA | ARCH RS K8S NET CTR DTR PTF PY GR CLD COM | — |
| 45 | NVIDIA | K8S GN DSYS CS API | — |
| 46* | NVIDIA | PTF SRV INF PY CPP | COMP CUDA OSS PROF |
| 47* | NVIDIA | PY CPP CS LNX DSYS PTF SRV INF CUDA ARCH COL PROF CTR K8S RS COM | GR COMP CLD IAC CI OBS OSS |
| 48* | NVIDIA | PY PTF PROF CS COM | OSS ARCH COMP SRV INF CUDA |
| 49 | Amazon | CPP DSYS | — |
| 50 | Amazon | PY CPP | LLM INF CUDA SRV PTF COMP |
| 51 | Amazon | CPP DSYS | MLO K8S RS CLD IAC REL DTR PTF CTR |
| 52* | Amazon | PY CPP PROF CUDA ARCH CS PTF COMP | GR COM |
| 53 | Google | CPP COMP | CS OSS CLD |
| 54* | Google | PY CPP GR DSYS COMP PROF | PTF RS ARCH LLM OSS |
| 55 | Google | CPP PROF ARCH DSYS REL | INF |

## 4. 各类岗位的必备技能

「核心」是该类中出现在要求里次数最多的技能，括号内为份数。类别是按职位内容人工划分的，有些岗位跨两类。

### LLM inference / serving engineer（19 份，其中初级 5 份）

- **核心**：Distributed systems（12）、Python（11）、LLM / ML inference 或 serving 经验（11）、C / C++（9）、Profiling / benchmarking / performance analysis（9）、具名 inference engine（7）、PyTorch / JAX / TensorFlow 使用（7）、GPU / accelerator 架构（6）、Go 或 Rust（6）
- **常见加分**：开源贡献（9）、CUDA / GPU kernel 编程（7）、LLM / ML inference 或 serving 经验（7）、ML compiler / framework internals（6）
- **解读**：能解释 latency、throughput、batching 和 GPU 利用率之间的取舍，并用测量结果证明。CUDA 在这类岗位里多为加分项。

### ML systems / GPU performance / kernel engineer（10 份，其中初级 5 份）

- **核心**：C / C++（10）、Python（8）、CUDA / GPU kernel 编程（6）、Profiling / benchmarking / performance analysis（6）、GPU / accelerator 架构（5）、PyTorch / JAX / TensorFlow 使用（4）、具名 inference engine（4）、LLM / ML inference 或 serving 经验（4）、ML compiler / framework internals（4）
- **常见加分**：开源贡献（8）、ML compiler / framework internals（4）、Profiling / benchmarking / performance analysis（3）、Quantization / mixed precision（2）
- **解读**：10 份的要求里都出现了 C/C++，其中少数写成「Python 或 C++」之类的任选项。需要懂 memory hierarchy，会用 Nsight 一类工具定位瓶颈，再写或改 kernel。compiler 知识（MLIR、XLA、TVM）常见于要求或加分项。

### Training infrastructure（8 份，其中初级 1 份）

- **核心**：Distributed training / parallelism（6）、Profiling / benchmarking / performance analysis（5）、PyTorch / JAX / TensorFlow 使用（4）、具名 inference engine（3）、LLM / ML inference 或 serving 经验（3）、Distributed systems（3）、Kubernetes（3）、Ray / Slurm（3）、CUDA / GPU kernel 编程（3）
- **常见加分**：开源贡献（4）、CUDA / GPU kernel 编程（3）、NCCL / collective communication（3）、Transformer / LLM 架构知识（2）
- **解读**：重点是 parallelism 策略、collective communication 和大规模任务的故障定位。推理引擎也会出现，因为 post-training 要同时跑训练和推理。

### ML platform / MLOps（6 份，其中初级 1 份）

- **核心**：沟通与跨团队协作（4）、Python（3）、Distributed systems（3）、LLM / ML inference 或 serving 经验（3）、API / backend service / SDK 设计（3）、MLOps 工具与平台（3）、生产运维 / reliability / on-call（3）、PyTorch / JAX / TensorFlow 使用（2）、公有云或 cloud infrastructure（2）
- **常见加分**：MLOps 工具与平台（2）、Terraform / IaC（2）、Distributed training / parallelism（2）、开源贡献（2）
- **解读**：更看重平台设计、API 易用性、可靠性和跨团队推动，不强调 kernel。样本只有 6 份，结论最弱。

### GPU cluster / Kubernetes infra（12 份，其中初级 2 份）

- **核心**：Kubernetes（11）、Go 或 Rust（8）、Linux / OS internals（8）、Python（7）、Distributed systems（7）、通用 networking（7）、Container / Docker / container runtime（6）、高速互联（5）、公有云或 cloud infrastructure（4）
- **常见加分**：开源贡献（3）、高速互联（3）、具名 inference engine（2）、Ray / Slurm（2）
- **解读**：资深岗要求懂 Kubernetes 内部机制（controller、CRD、scheduler），不只是会部署。Go 很常见，Linux 和网络排障是基础。

## 5. 初级岗位有什么不同

以下比较 14 份初级岗位和 41 份其他岗位的「要求」。

- **编程语言和 CS 基础更突出**：Python 13/14，C/C++ 9/14。算法、数据结构等 CS 基础在初级岗出现 6/14，其他岗只有 1/41。
- **仍然看重 ML 系统知识**：PyTorch 等框架 7/14，具名 inference engine 6/14。例如 SambaNova 的 ML Infrastructure 应届岗把 serving framework，以及 speculative decoding、KV cache、continuous batching 之类的技术写进了要求。
- **大规模运维经验要求低**：生产运维 / reliability 在初级岗的要求里是 0/14，其他岗是 11/41。distributed training 分别是 1/14 和 9/41。
- **Kubernetes 看方向**：初级岗 3/14 列为要求，包括两份集群/云平台岗和 NVIDIA 的推理系统实习。Graphcore 实习只要求了解 Pod、Deployment、Service 等基本概念。
- **CUDA 是差异化技能**：初级岗 3 份要求、4 份加分。其中 Amazon 的要求是从多个方向中任选至少两个。
- **可以用项目证明能力**：SambaNova 的 ML Infrastructure 和 Cloud Platform 应届岗在 distributed systems 等条目上接受课程或项目经历，Inferact co-op 还明确接受科研、开源和个人项目。
- **开源贡献很常见**：10/14 份初级岗列为加分项，没有一份列为要求。
- **应届岗不等于零经验**：NVIDIA 的 Inference and Model Optimization 应届岗要求硕士、博士或同等经验，外加两年相关工作或研究经历；Google 的早期职业岗要求已获得或即将获得博士学位。

## 6. 学习优先级（基于以上计数的判断）

1. **先打基础**：Python、C++、CS 基础、Linux、distributed systems 概念。
2. **再做一个可测量的推理项目**：用 PyTorch 和 vLLM / SGLang，测 TTFT、throughput、KV cache 和 batching 的影响，并保留 profiling 证据。
3. **然后选一个方向加深**：
   - 性能方向：CUDA / Triton、GPU 架构、quantization、ML compiler。
   - 集群方向：Kubernetes、Go、containers、observability、IaC、网络。
   - 训练方向：FSDP / Megatron、NCCL、Slurm / Ray、RDMA。
4. **尽量留下公开成果**：给 vLLM、SGLang、PyTorch 等项目提交贡献，或公开可复现的 benchmark。
