# IlliniGuide Serve on AWS Lambda, sized to stay in the always-free quota
# (1M requests and 400,000 GB-seconds a month). See docs/deployment_aws.md.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws     = { source = "hashicorp/aws", version = "~> 6.0" }
    archive = { source = "hashicorp/archive", version = "~> 2.4" }
  }
}

provider "aws" {
  region = var.region
  default_tags { tags = { project = var.name } }
}

variable "region" { default = "us-east-2" }
variable "name" { default = "illiniguide" }

variable "alert_email" {
  description = "Receives the budget and kill-switch emails. Null: no emails."
  type        = string
  default     = null
}

locals {
  memory_mb = 1024
  # Two tripwires on compute seconds. The daily one keeps a month inside the
  # free quota (30 x 12,000 s x 1 GB = 360,000 GB-s); the hourly one reacts
  # sooner to a flood.
  tripwires = {
    hourly = { period = 3600, seconds = 4000 }
    daily  = { period = 86400, seconds = 12000 }
  }
}

# ---------- The site ----------

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "site" {
  name               = "${var.name}-site"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

# The site may write its own logs and nothing else.
data "aws_iam_policy_document" "site" {
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.site.arn}:*"]
  }
}

resource "aws_iam_role_policy" "site" {
  role   = aws_iam_role.site.id
  policy = data.aws_iam_policy_document.site.json
}

resource "aws_cloudwatch_log_group" "site" {
  name              = "/aws/lambda/${var.name}-site"
  retention_in_days = 14
}

resource "aws_lambda_layer_version" "deps" {
  layer_name               = "${var.name}-deps"
  filename                 = "${path.module}/build/deps.zip"
  source_code_hash         = filebase64sha256("${path.module}/build/deps.zip")
  compatible_runtimes      = ["python3.13"]
  compatible_architectures = ["arm64"]
}

resource "aws_lambda_function" "site" {
  function_name    = "${var.name}-site"
  role             = aws_iam_role.site.arn
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "run.sh"
  filename         = "${path.module}/build/app.zip"
  source_code_hash = filebase64sha256("${path.module}/build/app.zip")
  memory_size      = local.memory_mb
  timeout          = 30
  layers = [
    aws_lambda_layer_version.deps.arn,
    "arn:aws:lambda:${var.region}:753240598075:layer:LambdaAdapterLayerArm64:30",
  ]

  environment {
    variables = {
      AWS_LAMBDA_EXEC_WRAPPER      = "/opt/bootstrap"
      AWS_LWA_INVOKE_MODE          = "response_stream"
      AWS_LWA_PORT                 = "8080"
      AWS_LWA_READINESS_CHECK_PATH = "/health"
      APP_ENV                      = "production"
      LLM_BACKEND                  = "evidence_only"
      EMBEDDING_BACKEND            = "onnx"
      EMBEDDING_ONNX_DIR           = "/var/task/model"
      DATABASE_URL                 = "sqlite:///file:/var/task/corpus.sqlite?mode=ro&immutable=1&uri=true"
      FRONTEND_DIST                = "/var/task/web"
      RATE_LIMIT_PER_MINUTE        = "60"
    }
  }

  # The kill switch changes this; a deploy must not silently undo it.
  lifecycle { ignore_changes = [reserved_concurrent_executions] }
  depends_on = [aws_iam_role_policy.site]
}

resource "aws_lambda_function_url" "site" {
  function_name      = aws_lambda_function.site.function_name
  authorization_type = "NONE"
  invoke_mode        = "RESPONSE_STREAM"
}

# A public URL needs both permissions. The second is limited to calls that
# come through the URL, so nobody can invoke the function directly.
resource "aws_lambda_permission" "url" {
  statement_id           = "PublicUrl"
  function_name          = aws_lambda_function.site.function_name
  action                 = "lambda:InvokeFunctionUrl"
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "invoke_via_url" {
  statement_id             = "PublicInvokeViaUrl"
  function_name            = aws_lambda_function.site.function_name
  action                   = "lambda:InvokeFunction"
  principal                = "*"
  invoked_via_function_url = true
}

# ---------- Cost protection: usage alarm -> SNS -> kill switch ----------

resource "aws_sns_topic" "guard" { name = "${var.name}-guard" }

resource "aws_cloudwatch_metric_alarm" "usage" {
  for_each            = local.tripwires
  alarm_name          = "${var.name}-usage-${each.key}"
  namespace           = "AWS/Lambda"
  metric_name         = "Duration" # milliseconds
  dimensions          = { FunctionName = aws_lambda_function.site.function_name }
  statistic           = "Sum"
  period              = each.value.period
  evaluation_periods  = 1
  threshold           = each.value.seconds * 1000
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.guard.arn]
}

data "archive_file" "guard" {
  type        = "zip"
  source_file = "${path.module}/guard.py"
  output_path = "${path.module}/build/guard.zip"
}

resource "aws_iam_role" "guard" {
  name               = "${var.name}-guard"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

data "aws_iam_policy_document" "guard" {
  statement {
    actions   = ["lambda:PutFunctionConcurrency"]
    resources = [aws_lambda_function.site.arn]
  }
  statement {
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.guard.arn}:*"]
  }
}

resource "aws_iam_role_policy" "guard" {
  role   = aws_iam_role.guard.id
  policy = data.aws_iam_policy_document.guard.json
}

resource "aws_cloudwatch_log_group" "guard" {
  name              = "/aws/lambda/${var.name}-guard"
  retention_in_days = 14
}

resource "aws_lambda_function" "guard" {
  function_name    = "${var.name}-guard"
  role             = aws_iam_role.guard.arn
  runtime          = "python3.13"
  architectures    = ["arm64"]
  handler          = "guard.handler"
  filename         = data.archive_file.guard.output_path
  source_code_hash = data.archive_file.guard.output_base64sha256
  timeout          = 15
  environment { variables = { TARGET_FUNCTION = aws_lambda_function.site.function_name } }
  depends_on = [aws_cloudwatch_log_group.guard]
}

resource "aws_lambda_permission" "guard" {
  function_name = aws_lambda_function.guard.function_name
  action        = "lambda:InvokeFunction"
  principal     = "sns.amazonaws.com"
  source_arn    = aws_sns_topic.guard.arn
}

resource "aws_sns_topic_subscription" "guard" {
  topic_arn = aws_sns_topic.guard.arn
  protocol  = "lambda"
  endpoint  = aws_lambda_function.guard.arn
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.alert_email == null ? 0 : 1
  topic_arn = aws_sns_topic.guard.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

resource "aws_budgets_budget" "monthly" {
  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = "1"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  dynamic "notification" {
    for_each = var.alert_email == null ? [] : [50, 100]
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = [var.alert_email]
    }
  }
}

output "url" { value = aws_lambda_function_url.site.function_url }
