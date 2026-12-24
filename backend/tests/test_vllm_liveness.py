"""The probe script runs inside the vLLM image, so it is loaded from its file here."""

import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "infra/k8s-vllm/engine/liveness.py"


@pytest.fixture
def engine(tmp_path):
    state = {"tokens": 5, "health": 200, "hung": False, "asked": 0}

    class Handler(BaseHTTPRequestHandler):
        def answer(self, body: str = "", status: int = 200) -> None:
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self) -> None:
            if self.path == "/health":
                self.answer(status=state["health"])
            elif self.path == "/metrics":
                self.answer(f'vllm:generation_tokens_total{{model_name="m"}} {state["tokens"]}\nvllm:other_total 9\n')
            else:
                self.answer(json.dumps({"data": [{"id": "m"}]}))

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            state["asked"] += 1
            if state["hung"]:
                time.sleep(0.5)
            self.answer("{}")

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    spec = importlib.util.spec_from_file_location("liveness", SCRIPT)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.URL, probe.STATE = f"http://127.0.0.1:{server.server_port}", str(tmp_path / "state.json")
    probe.QUIET_S, probe.ANSWER_S = 0.05, 0.1
    yield state, probe
    server.shutdown()


def test_moving_counters_are_enough(engine) -> None:
    state, probe = engine
    state["hung"] = True  # a very long queue looks like this to a new request
    for _ in range(3):
        assert probe.alive()
        state["tokens"] += 1
        time.sleep(0.06)
    assert state["asked"] == 0


def test_an_idle_engine_is_asked_for_one_token(engine) -> None:
    state, probe = engine
    assert probe.alive() and probe.alive() and state["asked"] == 0
    time.sleep(0.06)
    assert probe.alive() and state["asked"] == 1
    assert probe.alive() and state["asked"] == 1  # the quiet time starts again


def test_a_hung_engine_fails_every_time_although_health_is_fine(engine) -> None:
    state, probe = engine
    probe.alive()
    state["hung"] = True
    time.sleep(0.06)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            probe.alive()


def test_a_dead_engine_fails_at_once(engine) -> None:
    state, probe = engine
    state["health"] = 503
    with pytest.raises(OSError):
        probe.alive()
