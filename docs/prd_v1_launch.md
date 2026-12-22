# PRD — IlliniGuide Serve v1 Launch

**Status:** Partial. P0/P1 are implemented and tested locally; one metric gate is not met (Recall@3 on v1 labels), and
push, CI on GitHub and public hosting are pending. Results: [launch_v1_report.md](launch_v1_report.md)
**Date:** 2026-12-22

本文先定义"上线"是什么意思，再列出挡在前面的真实问题。每一项都有可以验证的
acceptance criteria；没有证据的项不能标成 Implemented。

## 1. Problem and users

UIUC ECE/CS 学生选课时，信息散在 Course Explorer、GPA 数据集和 catalog 文本里。
他们真正会问的是四类问题：

| Job | Example |
|---|---|
| 了解一门课 | "What is ECE 391 about?" / "What's the average GPA of CS 225?" |
| 判断能不能选 | "I've taken ECE 220 and CS 225. Can I take ECE 391?" |
| 两门课怎么选 | "Compare ECE 391 and CS 341" |
| 按方向选课 | "What should I take for AI infra after ECE 391?" |

产品承诺：**事实来自结构化工具和官方 catalog，LLM 只负责解释；证据不足就说不知道。**

## 2. What "launched" means

一个陌生人可以：

1. 在一台干净机器上用一条命令启动完整系统，并得到真实数据，而不是空库或 mock；
2. 在浏览器里完成上面四类任务，答案正确并带有可点击的来源；
3. 在 LLM 不可用时仍得到有用、且明确标注为降级的答案；
4. 看到系统是否健康，并能安全地发布新版本、从 pod 故障中恢复。

公网域名和托管账号属于项目所有者的决定（费用、账号、条款），不在自动化范围内。

## 3. Gaps found in the 2026-12-22 audit

| # | Gap | Evidence | Priority |
|---|---|---|---|
| G1 | 新环境没有数据：catalog 站点现在对脚本返回 bot challenge（HTTP 202、空 body），enrichment 脚本无法再运行 | 直接请求验证 | P0 |
| G2 | "I have taken ECE 220 … Can I take ECE 391?" 检查的是 ECE 220，且从不识别已修课程 | `plan_tools` 输出 | P0 |
| G3 | 先修课 parser 只认识 "Credit in …"，把 `ECE 220 or CS 233` 当成两门都要修 | `parse_prerequisite_groups` | P0 |
| G4 | 推荐只覆盖 12 门 ECE 课；UI 的 "Software"/"Hardware" 方向在后端没有对应 tag，永远为空 | `CORE_COURSE_TAGS` vs `RecommendPage.tsx` | P0 |
| G5 | GPA 问题不调用 GPA 工具；GPA 只有 20 行，且平均值不按学生数加权 | router、`get_gpa_stats` | P0 |
| G6 | LLM 失败时，用户看到 "TODO: this is the template fallback" | `answer_synthesis.py` | P0 |
| G7 | 整个 LLM stream 期间占用 DB connection；默认 pool 15，第 16 个并发 stream 会被卡住 | `chat.py` + SQLAlchemy 默认值 | P0 |
| G8 | `/compare`、`/recommend` 在 event loop 上做同步 DB I/O | `async def` routes | P0 |
| G9 | 推荐对每门课发多次查询（N+1） | `recommend_tools.py` | P1 |
| G10 | `/health` 永远返回 ok；没有 readiness | `health.py` | P0 |
| G11 | 生产环境会静默使用 mock LLM / mock embedding | env defaults | P0 |
| G12 | HTTP metric 用原始 path 做 label，扫描器可制造无限 cardinality | `main.py` middleware | P1 |
| G13 | 输入没有长度上限，没有 rate limit | `schemas.py`、nginx | P0 |
| G14 | 后端镜像没有 embedding 模型；Compose 只有 Postgres；没有 CI 和 K8s manifests | repo | P0 |
| G15 | 普通 UI 显示内部 score，违反 AGENTS.md §29.5；引用只能在 debug drawer 里看到；窄屏布局不可用 | frontend | P0 |
| G16 | 追问（"what are its prerequisites?"）丢失上下文 | `conversation_id` 未使用 | P1 |

## 4. Scope

### P0 — launch blockers

- **R1 Reproducible corpus.** 从官方 Course Explorer XML API 和公开 GPA 数据集生成带版本号的
  snapshot，提交进仓库；`bootstrap` 命令幂等地建表、导入、embedding。
- **R2 Correct advising.** 先修课解析为 AND/OR 表达式；区分 target course 和 completed courses；
  GPA 问题走 GPA 工具；推荐覆盖整个 ECE/CS 语料。
- **R3 Honest degradation.** `evidence_only` 模式 + circuit breaker；API 返回 `answer_mode`，UI 明确标注。
- **R4 Safe to expose.** 输入上限、edge rate limit、production config 校验、security headers、readiness。
- **R5 Usable UI.** 来源可见、score 隐藏、手机可用、错误可读。
- **R6 Shippable.** 全栈 Compose、CI、K8s manifests，且都实际运行过。

### P1

- **R7** 追问上下文；**R8** N+1 与 metric cardinality；**R9** Prometheus/Grafana live 验证。

### Non-goals for v1

用户账号、对话持久化、学位审核（degree audit）、选课/抢课、ECE/CS 以外的院系、
HPA、reranking。v1 不宣称任何未测量的 GPU 或答案质量数字。

## 5. Key decisions

| Decision | Alternative | Why |
|---|---|---|
| 提交 corpus snapshot | 部署时实时抓取 | 上线不能依赖第三方网站是否可用；snapshot 可 review、可回滚 |
| 改用 Course Explorer API | 绕过 catalog 站点的 bot challenge | 官方 API，一次请求覆盖一个系；绕过 bot 检测不可接受 |
| 规则 router + 规则解析器 | 让 LLM 判断先修课 | 错误可定位、可测试；LLM 会编造先修关系 |
| LLM 故障不影响 readiness | LLM 挂了就摘掉 pod | 没有 LLM 仍能给证据答案；摘掉所有 pod 会把部分故障放大成全站故障 |
| 追问由 client 发送最近几轮 | 服务端 session | 后端保持 stateless，可以随意扩容和重启 |
| Edge（nginx）限流 | 应用内限流 | 应用多副本时内存计数不准；edge 是单一入口 |

## 6. Success metrics (measured, not promised)

| Metric | Gate |
|---|---|
| 四类任务的 deterministic eval（intent、课程、先修结论、引用） | 100% of frozen cases → 36/36（首跑 26/36，修正 label 后） |
| Retrieval Recall@3（frozen v1 set） | 不低于已记录的 20/22 → **未达到：16/22**，原因见 report |
| Unsupported-question safety | 4/4 |
| 干净环境 `docker compose up` 到 ready | 成功，并记录耗时 |
| Gateway 并发 | 大于 DB pool size 的并发 stream 零错误 |
| K8s rolling update / pod kill | 期间请求错误数有记录 |

## 7. Risks

- Snapshot 会过期：文件记录 term 和抓取时间，UI 显示数据学期，刷新是一条命令。
- 规则解析有上限：无法判定时返回 `unknown` 并展示原文，不猜。
- 没有 GPU 的环境只能跑 `evidence_only` 或小模型；不得描述为 vLLM 生产服务。
