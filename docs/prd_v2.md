# PRD v2：公开链接、真实用户测试、算子优化、岗位技能

日期：2026-12-22。状态词：Implemented / Partial / Planned / Stretch。

## 1. 目标

| # | 需求 | 验收标准 |
|---|---|---|
| R1 | 点一个链接就能用 | 公网 HTTPS，不用登录；10 项冒烟检查全过；费用在免费额度内，有自动熔断 |
| R2 | 以真实用户身份反复测试并修复 | 每一轮的问题都变成回归测试，并重新部署 |
| R3 | vLLM 算子优化 / 融合 | 先 profile 再选目标；结果与原实现一致；引擎内 A/B 有重复实验；质量检查通过 |
| R4 | 对齐 AI infra 岗位 | 有来源的 JD 统计；缺口映射到具体工作 |

不做：公网 GPU 推理（没有免费的 GPU）、用外部 API 冒充自托管模型、用户账号。

## 2. To-do list

| 任务 | 状态 | 证据 |
|---|---|---|
| Lambda + SQLite + ONNX 部署，Terraform 管理 | Implemented | [deployment_aws.md](deployment_aws.md) |
| 限流、用量熔断 | Implemented | 同上，第 4、5 节 |
| 预算告警邮件 | Partial | 预算已建；收件人需要项目所有者自己填 |
| 四轮用户测试（约 105 个问题，含多轮对话） | Implemented | `backend/tests/test_student_questions.py` |
| 公网版对话引擎（意图分类器 + 确定性函数） | Implemented | [advisor_engine.md](advisor_engine.md) |
| 回答质量达到 ChatGPT 水平 | Partial | 七轮盲测从 2.27 升到 3.06（满分 5，5 为持平），**未达到**；免费额度内没有合适的 LLM |
| 公网版接入 LLM | Planned | 需要长期可用的 GPU；目前公网为 `evidence_only`，页面上有标注 |
| CUDA graph 尺寸对齐 | Implemented | [fused_ops.md](fused_ops.md) |
| SwiGLU + FP8 量化融合 kernel 与 vLLM 插件 | Implemented | 同上。prefill −4%，输出一致 |
| CI 校验 Terraform 和 Lambda 打包 | Implemented | `.github/workflows/ci.yml` |
| 自动部署（CD） | Planned | 需要在 AWS 建立对 GitHub 的信任关系和远端 state，由项目所有者决定 |
| 向 vLLM 上游提交 | Planned | 融合 pass 只有 AMD 版本，NVIDIA block-FP8 是空缺 |
| 自托管 LLM + 工具 | Implemented | 留出题 2.44 → 2.71；不用于公网站点，见 [llm_agent.md](llm_agent.md) |
| 用新的留出题重做一轮，重点是否定条件 | Planned | 现有留出题已经看过结果 |
| 盲标的检索标签 v3 | Planned | 现有 v2 标签不是盲标 |
| 多 GPU / 分布式推理 | Stretch | 当前只有一个 MIG 切片 |

## 3. 真实用户测试发现了什么

| 学生会这样问 | 原来的问题 | 修复 |
|---|---|---|
| easiest 400-level CS classes | 不会按 GPA 列课 | 新工具 `list_courses` |
| Which is harder, X or Y? | 只列两门课的资料，不回答 | 先直接比较 GPA，再说明 GPA 不等于难度 |
| which one is easier?（追问） | 丢掉前面的课程，列出全部课程 | 比较对话中最近的两门课 |
| Is A a prerequisite for B? | 列出整串先修课，让学生自己找 | 直接说明“必需”“可选其一”或“不在列表中” |
| What does ECE 220 unlock? | 当成普通课程介绍 | 反查先修课 |
| cs 440 and 446 | 丢掉第二门课 | 第二个编号沿用前一个 subject |
| Does CS 357 have a final exam? | 返回无关的课程描述 | 明确说数据里没有 |
| what's next for AI infrastructure?（附已修课程） | 返回已修课程的简介 | 识别为推荐，并检查先修 |
| freshman, what should I start with? | 找不到答案 | 列出 100-level 课程 |

第一版修复还引入过一个错误：“Can I take X without Y?” 的回答以 “No” 开头，意思正好相反。现在用不带 yes/no 的陈述句，并有测试。

仍有不足：先修判断不处理“同时修读”和成绩要求；推荐页面依赖人工整理的方向标签。

## 4. 岗位技能对照

来源：[ai_infra_jd_research.md](ai_infra_jd_research.md)，55 份 JD。样本是手工挑选的，只能看趋势。

| 技能（要求 / 加分） | 项目中的证据 | 缺口 |
|---|---|---|
| Python（32/2） | 后端、评测、vLLM 插件 | 无 |
| Distributed systems（26/2） | 准入控制、K8s 滚动更新与故障测试 | **大**：没有多节点或多 GPU |
| C/C++（26/1） | CUDA C++ kernel | 中：规模小 |
| Inference / serving（23/10） | vLLM 量化、KV cache、调度实验 | 小 |
| Profiling（23/5） | kernel 级 profile 决定优化目标 | 小 |
| Go / Rust（18/6） | 无 | **大** |
| Kubernetes（18/5） | 仅在 `kind` 中测试 | 中：没有 GPU 调度 |
| CUDA / kernels（12/12） | 融合 kernel | 中：没有写过 GEMM / attention |
| Open source（0/26） | 无 | **大**，也是出现最多的加分项 |

建议的下一步：先把融合 pass 整理成 vLLM 上游 PR（同时补开源和 C++），再考虑用 Go 写一个小型推理网关。
