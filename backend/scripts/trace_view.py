"""See where one agent turn spends its time, without installing Jaeger or Tempo.

    python -m scripts.trace_view --port 4318 --save spans.json   # receive, until Ctrl-C
    python -m scripts.trace_view spans.json                      # draw them

While it runs, start the app, the router and vLLM with
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 (vLLM: --otlp-traces-endpoint
http://localhost:4318/v1/traces and OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf).
It speaks OTLP over HTTP, so a real collector can take its place. For one user on
one machine: it keeps everything in memory.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

BAR = 40
# vLLM reports one span per request and puts the phases in attributes.
PHASES = (("queue", "gen_ai.latency.time_in_queue"), ("prefill", "gen_ai.latency.time_in_model_prefill"), ("decode", "gen_ai.latency.time_in_model_decode"))
SHOWN = ("outcome", "llm_calls", "round", "prompt_tokens", "completion_tokens", "replica", "attempt", "matched", "blocks", "status", "gen_ai.usage.prompt_tokens", "gen_ai.usage.completion_tokens")


def decode(body: bytes) -> list[dict[str, Any]]:
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    spans = []
    for resource in ExportTraceServiceRequest.FromString(body).resource_spans:
        service = next((a.value.string_value for a in resource.resource.attributes if a.key == "service.name"), "?")
        for scope in resource.scope_spans:
            for s in scope.spans:
                spans.append({
                    "trace": s.trace_id.hex(), "id": s.span_id.hex(), "parent": s.parent_span_id.hex(), "service": service, "name": s.name,
                    "start": s.start_time_unix_nano / 1e9, "end": s.end_time_unix_nano / 1e9, "error": s.status.code == 2,
                    "attributes": {a.key: getattr(a.value, a.value.WhichOneof("value")) for a in s.attributes if a.value.WhichOneof("value") in ("string_value", "int_value", "double_value", "bool_value")},
                })
    return spans


def receive(port: int, save: Path) -> None:
    spans: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            spans.extend(decode(gzip.decompress(body) if self.headers.get("Content-Encoding") == "gzip" else body))
            save.write_text(json.dumps(spans))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_: Any) -> None:
            pass

    print(f"waiting for spans on http://127.0.0.1:{port}, saving to {save}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def draw(spans: list[dict[str, Any]]) -> str:
    """One trace as text, children under their parent, on a common time axis."""
    ids = {s["id"] for s in spans}
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sorted(spans, key=lambda s: s["start"]):
        children[s["parent"] if s["parent"] in ids else ""].append(s)
    zero = min(s["start"] for s in spans)
    total = max(s["end"] for s in spans) - zero or 1e-9
    lines = []

    def line(label: str, start: float, seconds: float, note: str = "") -> None:
        left = min(BAR - 1, int((start - zero) / total * BAR))
        width = max(1, min(BAR - left, round(seconds / total * BAR)))
        lines.append(f"{label:<34} {seconds:7.2f} s |{' ' * left}{'#' * width}{' ' * (BAR - left - width)}| {note}".rstrip())

    def walk(parent: str, depth: int) -> None:
        for s in children[parent]:
            note = " ".join(f"{k.rpartition('.')[2]}={s['attributes'][k]}" for k in SHOWN if k in s["attributes"])
            line(f"{'  ' * depth}{s['service'].removeprefix('illiniguide-')}: {s['name']}", s["start"], s["end"] - s["start"], note + " ERROR" * s["error"])
            at = s["start"]
            for name, key in PHASES:
                if key in s["attributes"]:
                    line(f"{'  ' * (depth + 1)}{name}", at, s["attributes"][key])
                    at += s["attributes"][key]
            walk(s["id"], depth + 1)

    walk("", 0)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("spans", type=Path, nargs="?")
    parser.add_argument("--port", type=int, default=4318)
    parser.add_argument("--save", type=Path, default=Path("spans.json"))
    args = parser.parse_args()
    if args.spans is None:
        receive(args.port, args.save)
        return
    traces: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in json.loads(args.spans.read_text()):
        traces[s["trace"]].append(s)
    print("\n\n".join(draw(spans) for spans in traces.values()))


if __name__ == "__main__":
    main()
