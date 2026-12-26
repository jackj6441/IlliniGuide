"""Liveness probe for a vLLM pod: does the engine still make tokens?

vLLM's /health asks the API server, which lives on when the engine process
hangs. The router then takes the replica out, but nothing would restart it.

The token counters are the cheap check. They also stand still on an idle server,
so after QUIET_S without change this asks for one token, and only a request that
gets no answer counts as a failure. A busy server never gets that far: whatever
is queued, its counters move.
"""

import json
import os
import re
import sys
import time
import urllib.request

URL = os.getenv("PROBE_URL", "http://localhost:8000")
KEY = os.getenv("VLLM_API_KEY", "")  # the variable that vLLM itself reads
STATE = os.getenv("PROBE_STATE", "/tmp/liveness.json")
QUIET_S = float(os.getenv("PROBE_QUIET_S", "60"))
ANSWER_S = float(os.getenv("PROBE_ANSWER_S", "20"))
TOKENS = re.compile(r"^vllm:(?:generation|prompt)_tokens_total(?:\{.*\})? (\S+)$", re.M)


def get(path: str, body: dict | None = None, timeout: float = 5) -> str:
    data = None if body is None else json.dumps(body).encode()
    headers = {"content-type": "application/json"} | ({"authorization": f"Bearer {KEY}"} if KEY else {})
    request = urllib.request.Request(URL + path, data, headers)
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return answer.read().decode()


def alive() -> bool:
    get("/health")  # raises on 503: vLLM knows that its engine died
    tokens = sum(float(value) for value in TOKENS.findall(get("/metrics")))
    try:
        with open(STATE) as fh:
            last, since = json.load(fh)
    except (OSError, ValueError):
        last, since = None, 0.0
    if tokens == last:
        if time.time() - since < QUIET_S:
            return True
        model = json.loads(get("/v1/models"))["data"][0]["id"]
        get("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "1"}], "max_tokens": 1}, ANSWER_S)
    with open(STATE, "w") as fh:
        json.dump([tokens, time.time()], fh)
    return True


if __name__ == "__main__":
    try:
        alive()
    except Exception as exc:  # any failure means the same to the kubelet
        sys.exit(f"{type(exc).__name__}: {exc}")
