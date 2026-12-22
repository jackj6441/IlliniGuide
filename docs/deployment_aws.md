# AWS 部署（Lambda，always-free 额度内）

状态：**Implemented**（2026-12-22 上线，us-east-2）。公开网站运行 `evidence_only` 模式：回答由工具结果直接生成，**没有** LLM。自托管 vLLM 是另一条部署路径（[inference_optimization_report.md](inference_optimization_report.md)），不在这个链接后面。

## 1. 结构

```text
浏览器 ──HTTPS──> Lambda Function URL ──> Lambda Web Adapter ──> uvicorn (FastAPI)
                  (RESPONSE_STREAM)                                ├─ 前端静态文件
                                                                   ├─ corpus.sqlite（只读）
                                                                   └─ MiniLM int8（ONNX Runtime）
CloudWatch 用量告警 ──> SNS ──> guard Lambda ──> 把网站并发设为 0
```

全部资源由 [infra/aws/main.tf](../infra/aws/main.tf) 定义。

## 2. 为什么这样选

| 决定 | 原因 | 代价 |
|---|---|---|
| Lambda，不用 EC2 + RDS | 账号的 12 个月免费期已过，EC2/RDS 按小时收费；Lambda 每月 100 万次请求和 40 万 GB-秒长期免费 | 冷启动约 4 秒；不能放 GPU 或 vLLM |
| SQLite 只读文件，不用 PostgreSQL | 语料只有 1,513 个向量且从不在线写入，精确扫描比索引简单，recall 为 100% | 更新语料必须重新部署；数据大 100 倍后应换回 pgvector |
| ONNX Runtime，不用 PyTorch | Lambda 解压上限 250 MB，PyTorch 放不下 | 多一个需要验证一致性的后端 |
| int8 模型 | 23 MB，对比 fp32 的 90 MB；检索结果没有变差（见下） | 向量与 fp32 的 cosine 最低 0.981，所以语料和 query 必须用同一个文件 |
| Lambda Web Adapter | 同一个 FastAPI 应用不改代码就能跑，支持 SSE | 多一个外部 layer |

检索对比（top-3 命中）：

| 后端 | v1 标签（22 题） | v2 标签（22 题） | 安全题 |
|---|---:|---:|---:|
| PyTorch / ONNX fp32（向量一致） | 16 | 22 | 4/4 |
| ONNX int8 | 17 | 22 | 4/4 |

差一题不能说明 int8 更好，只能说明没有变差。

## 3. 部署和回滚

需要：AWS CLI 已登录、Terraform ≥ 1.6、`backend/.venv` 装有 `.[serverless]`。

```bash
./infra/aws/build.sh
```

```bash
cd infra/aws && terraform init && terraform apply
```

```bash
bash scripts/smoke_serverless.sh "$(cd infra/aws && terraform output -raw url)"
```

回滚：checkout 旧版本，重新 build 和 apply。Terraform state 只在本机，不入库；多人协作时应改用远端 state。

如果用 `aws login` 登录，Terraform 读不到凭证，先执行 `eval "$(aws configure export-credentials --format env)"`。

## 4. 费用和滥用防护

一个公开链接最坏的情况是被人刷。账号并发上限是 10，如果 10 个并发全月占满，约为 2,600 万 GB-秒，超出免费额度后大约每月 350 美元。所以有四层防护：

1. 应用内限流：每个来源 IP 每分钟 60 次，突发 20 次（单实例内存计数，多实例时实际上限更高）。
2. 账号并发上限 10。
3. **熔断开关**：1 小时内计算超过 4,000 秒，或 1 天内超过 12,000 秒时，自动把网站并发设为 0。被拒绝的请求不收费。2026-12-22 演练：触发后 3 秒内生效。
4. 每月 1 美元的 AWS Budget。默认**没有**收件人，需要自己设置：`terraform apply -var alert_email=<你的邮箱>`。

熔断后网站返回 429，需要人工恢复：

```bash
aws lambda delete-function-concurrency --function-name illiniguide-site --region us-east-2
```

## 5. 上线过程中踩过的坑

| 现象 | 根因 | 处理 |
|---|---|---|
| 首页返回 200，但内容是 `Runtime.ExitError` | 自定义启动脚本绕过了 Lambda 的 Python 引导，`/opt/python` 不在路径里；streaming URL 下崩溃也是 200 | `run.sh` 设置 `PYTHONPATH`；冒烟测试检查内容而不是状态码 |
| 限流可以绕过：40 个伪造 `X-Forwarded-For` 的请求全部通过 | Function URL 会原样传递客户端自己写的 `X-Forwarded-For` | 在 Lambda 上改用适配器注入的 `x-amzn-request-context` 中的来源 IP；复测 40 个中 18 个被拒 |

## 6. Interview notes

**Resume bullet**

> Deployed a RAG application on AWS Lambda with Terraform inside the always-free tier: read-only SQLite vector search, int8 ONNX embeddings, streaming responses, and an automatic kill switch that stops the function when usage alarms fire.

**60-second explanation**

> "The site has little traffic and a small read-only corpus, so paying for an always-on server and database made no sense. I packaged the same FastAPI app for Lambda. PyTorch doesn't fit in the 250 MB limit, so I moved the embedding model to ONNX Runtime and verified that the fp32 vectors match PyTorch, then checked on my retrieval cases that int8 doesn't lose hits. The main risk of a public URL is cost, so besides rate limiting I added alarms that set the function's concurrency to zero, and I tested that path."

**Questions**

1. *(L1) What is a cold start?* The first request on a new instance waits for the runtime, imports and model load, here about 4 s. Warm requests take tens of milliseconds.
2. *(L2) Why is a brute-force scan fine here?* 1,513 × 384 floats is one small matrix product. An index adds build time and approximate results and saves nothing at this size.
3. *(L2) How did you find that the rate limit could be bypassed?* I sent 40 requests with different forged `X-Forwarded-For` values, and none was limited. A client-controlled header is not an identity; only a value added by infrastructure you trust is.
4. *(L3) The kill switch causes an outage. Is that right?* For a free student project, yes: bounded cost matters more than availability. A paid product would scale, shed load per client, and page a person instead.
5. *(L3) What breaks first at 100× traffic?* The account's concurrency limit of 10, then the free quota. In-memory rate limits also become inaccurate with many instances, so they would move to a shared store.

**Student TODO**：用 `terraform apply -var alert_email=...` 加上你自己的邮箱，然后解释为什么这个邮箱不应该写进仓库。
