#!/bin/sh
# Lambda starts this script; the web adapter layer forwards requests to it.
# The layer's packages are only on the path of Lambda's own Python handler, so
# a custom start script has to add them.
export PYTHONPATH=/opt/python
exec python -m uvicorn app.main:app --host 127.0.0.1 --port "$AWS_LWA_PORT" --no-access-log
