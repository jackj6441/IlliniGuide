"""Kill switch: stop the public function when a usage alarm fires.

A concurrency of 0 rejects every request before it runs, and rejected
requests are not billed. A person turns the site back on:

    aws lambda delete-function-concurrency --function-name <name>
"""

import os

import boto3


def handler(event, context):
    boto3.client("lambda").put_function_concurrency(
        FunctionName=os.environ["TARGET_FUNCTION"], ReservedConcurrentExecutions=0
    )
